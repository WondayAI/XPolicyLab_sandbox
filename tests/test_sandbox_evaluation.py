"""The model owns the control loop. The environment owns the episode."""

import os
from contextlib import nullcontext
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
SDK = ROOT / "third_party/robosandbox_api"
if not (SDK / "src/robosandbox_api/__init__.py").exists():
    raise unittest.SkipTest("Initialize the RoboSandbox submodule for sandbox integration tests")
if str(SDK) not in sys.path:
    sys.path.insert(0, str(SDK))
from XPolicyLab.evaluation import EnvManager, PolicyManager
from demos.consumer.evaluation.demo_policy import DemoPolicy, eval_episode as sdk_eval_episode
from demos.provider.mock_robot import DemoSourceRobotEnv
from robosandbox_api import ErrorCode, SandboxError, hold_action
from robosandbox_api.access import SessionAuth, link_session
from XPolicyLab.evaluation.examiner import benchmark_root, examine
from XPolicyLab.evaluation.runner import PolicyRunner, load_config, run_episode
from XPolicyLab.policy.demo_policy import deploy
from XPolicyLab.policy.demo_policy.model import Model
from XPolicyLab.utils.process_data import get_robot_action_dim_info


class SandboxEvaluationTests(unittest.TestCase):
    def test_demo_defines_one_local_entry_point(self):
        self.assertEqual(deploy.eval_one_episode.__module__, deploy.__name__)
        self.assertFalse(hasattr(deploy, "eval_episode"))
        self.assertFalse(hasattr(deploy, "eval_one_episode_batch"))
        for cls in (Model, PolicyManager):
            self.assertFalse(hasattr(cls, "get_action_batch"))
            self.assertFalse(hasattr(cls, "update_obs_batch"))

    def test_one_or_many_slots_use_the_same_list_contract(self):
        for n in (1, 3):
            with self.subTest(num_envs=n), DemoSourceRobotEnv() as provider:
                provider.create_session(tasks="align_blocks", num_envs=n, max_steps=3)
                provider.reset()
                with link_session(env=provider) as link:
                    env = EnvManager(link)
                    policy = PolicyManager(Model, {}, env)
                    model = policy.model
                    with patch.object(model, "reset", wraps=model.reset) as reset, \
                         patch.object(model, "update_obs", wraps=model.update_obs) as observe, \
                         patch.object(model, "get_action", wraps=model.get_action) as predict:
                        deploy.eval_one_episode(env, policy)
                    ids = list(range(n))
                    reset.assert_called_once_with()
                    self.assertEqual([c.args[0] for c in predict.call_args_list], [ids, ids])
                    self.assertEqual([[o["env_idx"] for o in c.args[0]] for c in observe.call_args_list],
                                     [ids, ids, ids])
                    self.assertEqual(env.step_counts, [3] * n)

    def test_env_ids_defaults_to_all_slots_and_supports_take_action_chunk(self):
        with DemoSourceRobotEnv() as provider:
            provider.create_session(tasks="align_blocks", num_envs=2, max_steps=3)
            provider.reset()
            with link_session(env=provider) as link:
                env = EnvManager(link)
                policy = PolicyManager(Model, {}, env)
                frames = env.get_obs()["observations"]
                policy.update_obs(frames)
                chunks = policy.get_action()
                self.assertEqual(len(chunks[0]), 2)
                res = env.take_action_chunk(chunks)
                self.assertEqual(res["executed_steps"], [2, 2])
                res2 = env.take_action_chunk([[chunks[1][0]]], env_ids=[1])
                self.assertEqual(res2["executed_steps"], [0, 1])
                self.assertEqual(env.step_counts, [2, 3])

    def test_benchmark_root_prefers_explicit_then_parent_then_sdk(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            module = root / "XPolicyLab/evaluation/examiner.py"
            with patch("XPolicyLab.evaluation.examiner.__file__", str(module)):
                for name, marker in (("RoboDojo", "env_cfg/sim/sim_config.yml"),
                                     ("RoboTwin", "env_cfg/task_config/_eval_step_limit.yml")):
                    key = name.upper() + "_ROOT"
                    with self.subTest(name=name), patch.dict(os.environ, {key: ""}):
                        self.assertIsNone(benchmark_root(name))
                        (root / marker).parent.mkdir(parents=True)
                        (root / marker).touch()
                        self.assertEqual(benchmark_root(name), root)
                        os.environ[key] = str(root / "custom")
                        self.assertEqual(benchmark_root(name), root / "custom")

    def test_sdk_and_xpolicylab_drive_the_same_episode(self):
        def record(use_sdk, n):
            with DemoSourceRobotEnv() as provider:
                provider.create_session(tasks="align_blocks", num_envs=n, max_steps=4)
                provider.reset(seeds=list(range(n)))
                if n == 3:
                    # Slot 1 finishes halfway through the second prediction.
                    obs = provider.get_obs(env_ids=[1])["observations"][0]
                    provider.take_action([hold_action(obs, provider.action_spec)], env_ids=[1])
                with link_session(env=provider) as link, \
                     patch.object(link, "get_obs", wraps=link.get_obs) as read, \
                     patch.object(link, "take_action", wraps=link.take_action) as step:
                    if use_sdk:
                        with patch("builtins.print"):
                            sdk_eval_episode(link, DemoPolicy(link.action_spec))
                    else:
                        run_episode(link, "demo_policy")
                    self.assertTrue(link.is_done)
                    reads = [c.kwargs["env_ids"] for c in read.call_args_list]
                    moves = [(c.kwargs["env_ids"], c.args[0]) for c in step.call_args_list]
                return reads, moves, provider.finish()["scores"]

        for n in (1, 3):
            with self.subTest(num_envs=n):
                actual = record(False, n)
                np.testing.assert_equal(actual, record(True, n))
                self.assertEqual(actual[0][-1], [0] if n == 1 else [0, 2])
                self.assertEqual(actual[2], [1.0] * n)

    def test_same_session_accepts_joint_and_ee_and_rejects_conflict(self):
        with DemoSourceRobotEnv() as provider:
            provider.create_session(tasks="align_blocks", num_envs=1, max_steps=4)
            provider.reset(seeds=[0])
            with link_session(env=provider) as link:
                env = EnvManager(link)
                obs = env.get_obs()["observations"][0]
                joint_act = hold_action(obs, env.action_spec)
                self.assertEqual(list(joint_act["left_arm"]), ["joint_state"])
                ee_act = {
                    "left_arm": {"ee_pose": obs["state"]["left_arm"]["ee_pose"]},
                    "left_ee": {"joint_state": obs["state"]["left_ee"]["joint_state"]},
                    "right_arm": {"ee_pose": obs["state"]["right_arm"]["ee_pose"]},
                    "right_ee": {"joint_state": obs["state"]["right_ee"]["joint_state"]},
                }
                conflict_act = {
                    **joint_act,
                    "left_arm": {
                        "joint_state": obs["state"]["left_arm"]["joint_state"],
                        "ee_pose": obs["state"]["left_arm"]["ee_pose"],
                    },
                }
                self.assertEqual(env.take_action([joint_act])["step_counts"], [1])
                self.assertEqual(env.take_action([ee_act])["step_counts"], [2])
                with self.assertRaises(SandboxError) as err:
                    env.take_action([conflict_act])
                self.assertIs(err.exception.code, ErrorCode.INVALID_ACTION)
                self.assertEqual(env.step_counts, [2])
            provider.finish()
            provider.reset(seeds=[1])
            with link_session(env=provider) as link, \
                 patch.object(link, "take_action", wraps=link.take_action) as step:
                self.assertEqual(run_episode(link, "demo_policy", action_type="ee"), [4])
                for call in step.call_args_list:
                    sent = call.args[0][0]
                    self.assertEqual(list(sent["left_arm"]), ["ee_pose"])
                    self.assertEqual(list(sent["right_arm"]), ["ee_pose"])

    def test_local_jpeg_frames_reach_model_in_rgb_with_current_ids(self):
        with DemoSourceRobotEnv() as provider:
            provider.create_session(tasks="align_blocks", num_envs=3, image_encoding="jpeg")
            provider.reset()
            with link_session(env=provider) as link:
                env = EnvManager(link)
                policy = PolicyManager(Model, {}, env)
                for ids in ([0, 1, 2], [2, 0]):
                    frames = env.get_obs(env_ids=ids)["observations"]
                    policy.update_obs(frames, ids)
                color = policy.model.obs_buffer[2]["vision"]["cam_head"]["color"]
                self.assertIsInstance(color, np.ndarray)
                self.assertEqual((color.dtype, color.shape), (np.uint8, (24, 24, 3)))
                self.assertGreater(color[8, 2, 0], 150)
                self.assertLess(color[8, 2, 2], 20)
                self.assertEqual(list(policy.model.obs_buffer), [2, 0])
                self.assertEqual(len(policy.model.get_action([2, 0])), 2)

    def test_examiner_rejects_wrong_robot_before_reset_and_releases_session(self):
        args = Mock(benchmark="RoboTwin", task="align_blocks", robot="typo",
                    num_envs=1, max_steps=3, mode="sim", seed=0)
        with DemoSourceRobotEnv() as env, patch("XPolicyLab.evaluation.examiner.connect_rpc") as rpc:
            rpc.return_value.__enter__.return_value = env
            with patch.object(env, "_build_task_spec", wraps=env._build_task_spec) as build_spec:
                spec = env._build_task_spec("align_blocks", "aloha_agilex")
                spec["bench_name"] = args.benchmark
                build_spec.return_value = spec
                with patch.object(env, "reset", wraps=env.reset) as reset:
                    with self.assertRaisesRegex(ValueError, "typo.*aloha_agilex"):
                        examine("unused", "unused", args)
                    reset.assert_not_called()
                self.assertIsNone(env.health()["active_session_id"])

    def test_environment_owns_runtime_fields(self):
        config = yaml.safe_load((ROOT / "policy/demo_policy/deploy.yml").read_text())
        self.assertEqual(set(config), {"policy_name", "ckpt_name", "action_horizon"})
        with DemoSourceRobotEnv() as provider:
            provider.create_session(tasks="cover_blocks", num_envs=2)
            reset = provider.reset(seeds=[9, 12])
            with link_session(env=provider) as link:
                private = EnvManager(link)
                self.assertNotIn("seed", private.model_metadata())
                self.assertNotIn("seeds", private.model_metadata())
                self.assertNotIn("action_type", private.model_metadata())
                env = EnvManager(link, seeds=reset["seeds"])
                policy = PolicyManager(Model, {**config, "action_type": "ee"}, env)
                cfg = policy.model_cfg
                self.assertEqual((cfg["bench_name"], cfg["task_name"]), ("MockRobot", "cover_blocks"))
                self.assertEqual((cfg["action_type"], cfg["env_cfg_type"]), ("ee", "arx_x5"))
                self.assertEqual((cfg["seed"], cfg["seeds"], cfg["num_envs"]), (9, [9, 12], 2))
                self.assertEqual(policy.model.action_dim, 16)
                self.assertEqual(policy.model.robot_action_dim_info, {"arm_dim": [6, 6], "ee_dim": [1, 1]})
                self.assertFalse(hasattr(env, "take_action_batch"))
                for key in ("bench_name", "task_name", "env_cfg_type", "seed", "num_envs", "gpu_id"):
                    with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                        PolicyManager(Model, {**config, key: None}, private)
                with patch.object(Model, "max_num_envs", 1), self.assertRaisesRegex(ValueError, "at most 1"):
                    PolicyManager(Model, config, env)

    def test_description_widths_do_not_count_physical_fingers(self):
        robot = {"parts": {"arm": {"joint_dim": 7},
                           "ee": {"control_dim": 1, "joint_names": ["finger1", "finger2"]}}}
        self.assertEqual(get_robot_action_dim_info(robot), {"arm_dim": [7], "ee_dim": [1]})
        del robot["parts"]["ee"]["control_dim"]
        with self.assertRaisesRegex(ValueError, "control_dim"):
            get_robot_action_dim_info(robot)

    def test_mid_chunk_completion_preserves_ids_and_history(self):
        with DemoSourceRobotEnv() as provider:
            provider.create_session(tasks="align_blocks", num_envs=3, max_steps=3)
            provider.reset()
            with link_session(env=provider) as link:
                action = hold_action(link.initial_obs()[1], link.action_spec)
                link.take_action([action], env_ids=[1])
                link.take_action([action], env_ids=[1])
                with patch.object(link, "take_action", wraps=link.take_action) as step, \
                     patch.object(link, "get_obs", wraps=link.get_obs) as read:
                    self.assertEqual(run_episode(link, "demo_policy"), [3, 3, 3])
                    self.assertTrue(link.is_done)
                    for call in (step, read):
                        self.assertEqual([c.kwargs["env_ids"] for c in call.call_args_list],
                                         [[0, 1, 2], [0, 2], [0, 2]])

    def test_invalid_action_rejected_by_environment(self):
        with DemoSourceRobotEnv() as provider:
            provider.create_session(tasks="align_blocks")
            provider.reset()
            with link_session(env=provider) as link:
                env = EnvManager(link)
                model = PolicyManager(Model, {}, env)
                with patch.object(model, "get_action", return_value=[[{}]]):
                    with self.assertRaises(SandboxError):
                        deploy.eval_one_episode(env, model)
                self.assertEqual(link.step_counts, [0])

    def test_null_checkpoint_preserves_deployment_default(self):
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "deploy.yml"
            config.write_text("policy_name: demo_policy\nckpt_name: pretrained\n")
            for ckpt in (None, "", " ", "null", " NULL "):
                self.assertEqual(load_config(config, "demo_policy", ckpt)["ckpt_name"], "pretrained")
            self.assertEqual(load_config(config, "demo_policy", "best")["ckpt_name"], "best")

    def test_reuse_model_reset_and_seed_visibility(self):
        runner = PolicyRunner("demo_policy")
        self.addCleanup(runner.close)
        with DemoSourceRobotEnv() as env:
            env.create_session(tasks="align_blocks", num_envs=2, max_steps=2)
            for i, seeds in enumerate(([10, 11], [12, 13], None)):
                env.reset(seeds=seeds)
                with link_session(env=env) as link:
                    self.assertEqual(runner.run(link, seeds=seeds), [2, 2])
                if i == 0:
                    model = runner.policy.model
                    model.reset = Mock(wraps=model.reset)
                self.assertIs(model, runner.policy.model)
                self.assertEqual(model.model_cfg.get("seeds"), seeds)
                self.assertEqual(model.model_cfg.get("seed"), seeds[0] if seeds else None)
                env.finish()
            self.assertEqual(model.reset.call_count, 2)
        with DemoSourceRobotEnv() as other:
            other.create_session(tasks="cover_blocks", num_envs=2)
            other.reset()
            with link_session(env=other) as link, self.assertRaisesRegex(ValueError, "task_name"):
                runner.run(link)
            self.assertEqual(other.get_obs()["step_counts"], [0, 0])

    def test_policy_timeout_revokes_grant_and_releases_worker_and_session(self):
        for rounds in (1, 2):
            with self.subTest(rounds=rounds), tempfile.TemporaryDirectory() as folder:
                pid_file = Path(folder) / "pid"
                script = ("import os,sys,time; from pathlib import Path; "
                          "Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(60)")
                args = SimpleNamespace(mode="debug", task="align_blocks", robot="arx_x5",
                                       num_envs=1, max_steps=1, seed=0,
                                       episodes=rounds, timeout_s=1.0, command=[sys.executable, "-c", script, str(pid_file)])
                grant = SessionAuth("unused", "unused", "grant", 9999999999)
                with DemoSourceRobotEnv() as env, \
                     patch("XPolicyLab.evaluation.examiner.connect_rpc", return_value=nullcontext(env)), \
                     patch("XPolicyLab.evaluation.examiner.issue_token", return_value=grant), \
                     patch("XPolicyLab.evaluation.examiner.revoke_token") as revoke, \
                     patch.object(env, "finish", wraps=env.finish) as finish:
                    with self.assertRaisesRegex(TimeoutError, "round 1"):
                        examine("unused", "unused", args)
                    revoke.assert_called_once_with(env, grant.grant_id)
                    finish.assert_not_called()
                    self.assertIsNone(env.health()["active_session_id"])
                    with self.assertRaises(ProcessLookupError):
                        os.kill(int(pid_file.read_text()), 0)

    def test_each_round_gets_fresh_seeds_and_a_separate_grant(self):
        args = SimpleNamespace(mode="debug", task="align_blocks", robot="arx_x5",
                               num_envs=2, max_steps=1, seed=7,
                               episodes=3, timeout_s=20, command=["unused"])
        grants = [SessionAuth("unused", "unused", str(i), 9999999999) for i in range(3)]
        runner = PolicyRunner("demo_policy")
        self.addCleanup(runner.close)
        requests = []

        def drive(payload, number):
            self.assertEqual(revoke.call_count, number - 1)
            requests.append((payload["grant_id"], payload["seeds"]))
            with link_session(env=env) as link:
                runner.run(link, seeds=payload["seeds"])

        with DemoSourceRobotEnv() as env, \
             patch("XPolicyLab.evaluation.examiner.connect_rpc", return_value=nullcontext(env)), \
             patch("XPolicyLab.evaluation.examiner.policy_worker", return_value=nullcontext(drive)) as worker, \
             patch("XPolicyLab.evaluation.examiner.issue_token", side_effect=grants), \
             patch("XPolicyLab.evaluation.examiner.revoke_token") as revoke:
            examine("unused", "unused", args)
            worker.assert_called_once_with(args.command, 3, 20)
            self.assertEqual(requests, [("0", [7, 8]), ("1", [9, 10]), ("2", [11, 12])])
            self.assertEqual([c.args[1] for c in revoke.call_args_list], ["0", "1", "2"])
            self.assertIsNone(env.health()["active_session_id"])

    def launch(self, n, mode, *, encoded=False, examiner="current", path=None, episodes=1, checkpoint="demo"):
        paths = [str(Path(sys.executable).parent), os.environ["PATH"]]
        if path:
            paths.insert(0, str(path))
        child_env = dict(os.environ, EVAL_ENV_TYPE="debug", EVAL_MAX_STEPS="3", NUM_ENVS=str(n),
                         DEBUG_OBS_ENCODED=str(int(encoded)), PATH=os.pathsep.join(paths),
                         EVAL_EPISODES=str(episodes), EVAL_TIMEOUT_S="15")
        return subprocess.run(
            ["bash", str(ROOT / "policy/demo_policy/eval.sh"), "RoboDojo", "stack_bowls",
             checkpoint, "arx_x5", mode, "7", "0", "0", "current", examiner],
            env=child_env, text=True, capture_output=True, timeout=30,
        )

    def test_split_process_debug_launcher(self):
        for n, action_type, encoded in ((1, "joint", False), (3, "ee", True)):
            with self.subTest(n=n, action_type=action_type, encoded=encoded):
                result = self.launch(n, action_type, encoded=encoded)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f"Control steps by slot: {[3] * n}", result.stdout)
                self.assertIn("image_encoding=" + ("jpeg" if encoded else "raw"), result.stdout)
                self.assertIn(f"Scores: {[1.0] * n}", result.stdout)
                self.assertIn("[MAIN] eval finished", result.stdout)

    def test_debug_respects_provider_capacity(self):
        result = self.launch(9, "joint")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("max_slots=8", result.stderr)
        self.assertNotIn("[POLICY]", result.stdout)

    def test_multiple_resets_over_rpc(self):
        result = self.launch(2, "ee", encoded=True, episodes=3, checkpoint="null")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count("Control steps by slot: [3, 3]"), 3)
        self.assertEqual(result.stdout.count("Scores: [1.0, 1.0]"), 3)
        self.assertIn("3 rounds, 6 trials, mean score=1.000000", result.stdout)

    def test_current_policy_python_survives_examiner_activation(self):
        # Exercise a mixed launch without requiring a real Conda install.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for name in ("caller", "examiner"):
                binary = base / name / "bin/python"
                binary.parent.mkdir(parents=True)
                binary.write_text(f'#!/bin/bash\necho "{name} $2" >> "{base}/log"\nexec "{sys.executable}" "$@"\n')
                binary.chmod(0o755)
            conda = base / "caller/bin/conda"
            conda.write_text(f'#!/bin/bash\necho "{base}"\n')
            conda.chmod(0o755)
            hook = base / "etc/profile.d/conda.sh"
            hook.parent.mkdir(parents=True)
            hook.write_text(f'conda() {{ export CONDA_PREFIX="{base}/$2"; export PATH="$CONDA_PREFIX/bin:$PATH"; }}\n')
            result = self.launch(1, "joint", examiner="examiner", path=conda.parent)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((base / "log").read_text().splitlines(), [
                "examiner XPolicyLab.evaluation.examiner", "caller XPolicyLab.evaluation.runner",
            ])
