"""Exercise deployed Sandbox contracts on CPU, independently of the training environments."""

import ast
from pathlib import Path
import runpy
import subprocess
from types import SimpleNamespace
import unittest

import numpy as np

from XPolicyLab.evaluation import EnvManager, PolicyManager, examiner
from XPolicyLab.evaluation.runner import PolicyRunner, load_config
from XPolicyLab.policy.demo_policy.model import Model as HoldPolicy
from XPolicyLab.utils.policy_io import (
    action_from_features, named_observation, pack_observation, unpack_action,
)
from robosandbox_api.access import link_session


ROOT = Path(__file__).resolve().parents[1]
STANDARD = """
ACT AHA_WAM Abot_M0 Being_H05 CloudRobo_WM DP Dexora_1B Discrete_Forcing EWAM Era0 EventVLA Evo_1
FastWAM GR00T_N17 GalaxeaVLA GigaWorldPolicy H_RDT Hy_Embodied_05_VLA InternVLA_A1 InternVLA_A1_5
InternW0_delta KinRT LDA_1B LingBot_VA LingBot_VLA ME_Dex_1_0 MWA_Phoenix MachEmbodied-U0 MolmoAct2
OpenVLA_OFT OpenWAM PICA_WAM PatchWAM Pi_0 Pi_05 Pi_0_Fast PrismWAM RDT_1B RISE ResWAM
Rex_M1_preview SANA_Robot SimpleMemVLA SmolVLA Spatial_Forcing StarVLA TinyVLA UniWAM WorldLA
WorldScape_Policy_2 X_VLA X_WAM Xiaomi_Robotics_0 Xiaomi_Robotics_1
""".split()


STATEFUL = """
A1 Awomo05 Dexbotic_DM0 DreamZero G05 GO1
GO_3_Nano_preview HWM_CogWAM Liber_0_lite Liber_0_preview ME_Brain_1 Meituan_Robotics_0
Mem_0 OpenDM Simate_beta Spirit_v15 VPP2 WallX
""".split()


class MigrationTests(unittest.TestCase):
    def environment(self, slots=2, depth=False):
        provider = examiner.make_environment(SimpleNamespace(mode="debug", benchmark="RoboDojo", depth=depth))
        self.addCleanup(provider.close)
        provider.create_session(tasks="align_blocks", env_cfg_type="arx_x5", num_envs=slots, max_steps=3,
                                image_encoding="jpeg", sensors={"depth": depth})
        return provider

    def test_checkpoint_layouts(self):
        for arms, hands in [([6], [0]), ([7], [1]), ([6, 7], [1, 20])]:
            dims = {"arm_dim": arms, "ee_dim": hands}
            for mode in ("ee", "joint"):
                with self.subTest(arms=arms, mode=mode):
                    width = (7 * len(arms) if mode == "ee" else sum(arms)) + sum(hands)
                    vectors = np.arange(width * 2).reshape(2, width)
                    for vector, action in zip(vectors, unpack_action(vectors, mode, dims), strict=True):
                        obs = {"state": action}
                        np.testing.assert_array_equal(pack_observation(obs, mode, dims), vector)
                        restored = action_from_features(named_observation(obs)["state"])
                        np.testing.assert_array_equal(pack_observation({"state": restored}, mode, dims), vector)
                    with self.assertRaisesRegex(ValueError, "width"):
                        unpack_action(vectors[:, :-1], mode, dims)

    def test_depth_is_opt_in(self):
        provider = self.environment(depth=True)
        provider.reset()
        for grant in (False, True):
            with link_session(env=provider, sensors={"depth": grant}) as link:
                frame = EnvManager(link).get_obs()["observations"][0]
                self.assertEqual(set(frame["vision"]), {"cam_head", "cam_left_wrist", "cam_right_wrist"})
                for camera in frame["vision"].values():
                    self.assertEqual(camera["color"].shape, (24, 24, 3))
                    self.assertEqual("depth" in camera, grant)

    def test_standard_adapters(self):
        class Fixture(HoldPolicy):
            def __init__(self, config):
                super().__init__({**config, "action_horizon": 2})

            deployment_keys = None

        provider = self.environment()
        for name in STANDARD + STATEFUL:
            with self.subTest(policy=name):
                directory = ROOT / "policy" / name
                config = load_config(directory / "deploy.yml", name)
                self.assertIn(config["action_type"], ("joint", "ee"))
                self.assertIn("Model as Policy", (directory / "__init__.py").read_text())
                subprocess.run(["bash", "-n", directory / "eval.sh"], check=True)
                self.assertIn("scripts/run_eval.sh", (directory / "eval.sh").read_text())
                model = directory / "model.py"
                compile(model.read_text(), str(model), "exec")
                source = directory / "_adapter_base.py" if name in ("InternW0_delta", "PICA_WAM") else model
                if name == "HWM_CogWAM":
                    source = directory / "CogWAM/cogwam/eval/robodojo_policy.py"
                methods = {node.name: node for cls in ast.parse(source.read_text()).body
                           if isinstance(cls, ast.ClassDef) and cls.name in ("Model", "StatefulWAMAdapter")
                           for node in cls.body if isinstance(node, ast.FunctionDef)}
                for key in ("update_obs", "get_action"):
                    self.assertNotIn(key + "_batch", methods)
                    self.assertIn("env_ids", [arg.arg for arg in methods[key].args.args])
                deploy = runpy.run_path(str(directory / "deploy.py"))
                self.assertNotIn("eval_one_episode_batch", deploy)
                provider.reset()
                with link_session(env=provider) as link:
                    env = EnvManager(link)
                    manager = PolicyManager(Fixture, config, env)
                    deploy["eval_one_episode"](env, manager.policy)
                    self.assertEqual(env.step_counts, [3, 3])
                    manager.close()

    def test_real_adapter_loops_with_builtin_dummy_predictions(self):
        for name in ("FastWAM", "PatchWAM"):
            with self.subTest(policy=name):
                runner = PolicyRunner(name)
                self.addCleanup(runner.close)
                runner.config["allow_dummy_policy"] = True
                provider = self.environment()
                for _ in range(2):
                    provider.reset()
                    with link_session(env=provider) as link:
                        self.assertEqual(runner.run(link), [3, 3])
