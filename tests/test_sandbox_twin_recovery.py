"""Exercise RoboTwin recovery with the real examiner, RPC grants and demo runner."""

import json
import os
from pathlib import Path
import signal
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SDK = ROOT / "third_party/robosandbox_api"
TWIN = SDK / "third_party/RoboTwin"
if not (TWIN / "env_cfg/task_config/demo_clean.yml").is_file():
    raise unittest.SkipTest("Initialize the RoboSandbox and RoboTwin submodules")
if str(SDK) not in sys.path:
    sys.path.insert(0, str(SDK))

from adapters.robotwin import RoboTwinEnv
from robosandbox_api import ErrorCode, SandboxError
from XPolicyLab.evaluation import examiner


class _Task:
    """Replace only SAPIEN and the physics of one two-arm task."""

    robot = SimpleNamespace(left_entity_origion_pose=SimpleNamespace(p=[0, 0, 0], q=[1, 0, 0, 0]))
    plan_success = True

    def __init__(self):
        self.scenes = []

    def setup_demo(self, now_ep_num, seed, **kwargs):
        self.scenes.append((seed, now_ep_num, kwargs["embodiment"]))
        self.seed, self.ep_num = seed, now_ep_num
        self.expert = self.eval_success = False
        self.steps = 0

    def play_once(self):
        self.expert = True
        return {"info": {"{A}": "020_hammer/base0", "{a}": "left"}}

    def set_instruction(self, text):
        self.instruction = text

    def check_success(self):
        return self.expert or self.steps >= 2

    def get_obs(self):
        return {"joint_action": {
            "left_arm": np.zeros(6), "right_arm": np.zeros(6),
            "left_gripper": 0.5, "right_gripper": 0.5,
        }}

    def take_action(self, action, mode):
        # Fail before any motion, after one motion, and after the winning motion.
        if (self.seed, self.steps) in {(100000, 0), (100002, 1), (100003, 2)}:
            raise RuntimeError("simulated physics fault")
        self.steps += 1
        self.eval_success = self.check_success()


class RoboTwinRecoveryTests(unittest.TestCase):
    def evaluate(self, task, robot, output, episodes=3):
        command = [
            "examiner", "--mode", "sim", "--benchmark", "RoboTwin",
            "--task", "beat_block_hammer", "--robot", robot, "--seed", "0",
            "--max-steps", "4", "--timeout-s", "15", "--output", str(output),
            "--command", sys.executable, "-B", "-m", "XPolicyLab.evaluation.runner", "--policy", "demo_policy",
        ]
        if episodes is not None:
            command[1:1] = ["--episodes", str(episodes)]
        env = {
            "ROBOSANDBOX_API_ROOT": str(SDK), "ROBOTWIN_ROOT": str(TWIN),
            "ROBOTWIN_TASK_CONFIG": "demo_clean", "ROBOTWIN_ASSETS_PATH": "",
            "PYTHONPATH": os.pathsep.join([str(ROOT.parent), str(SDK / "src"), os.getenv("PYTHONPATH", "")]),
        }
        with patch.object(sys, "argv", command), patch.dict(os.environ, env), \
             patch.object(RoboTwinEnv, "_instantiate_native", return_value=task):
            examiner.main()

    def test_first_motion_retry_and_later_faults_keep_native_scores(self):
        task = _Task()
        with tempfile.TemporaryDirectory() as folder:
            self.evaluate(task, "arx_x5", folder)
            report = json.loads((Path(folder) / "_result.json").read_text())
            rate = (Path(folder) / "_result.txt").read_text().strip().splitlines()[-1]
        self.assertEqual(task.scenes, [
            (seed, episode, ["aloha-agilex"])
            for seed, episode in [(100000, 0), (100001, 0), (100002, 1), (100003, 2)]
            for _ in range(2)  # expert and policy
        ])
        self.assertEqual(report["eval_time"], 3)
        self.assertEqual(report["profile"], "arx_x5")
        self.assertEqual(report["env_cfg_type"], "aloha_agilex")
        self.assertEqual(report["eval_instruction"], "seen")
        self.assertEqual([(d["seed"], d["score"]) for d in report["details"].values()],
                         [(100001, 1.0), (100002, 0.0), (100003, 1.0)])
        self.assertAlmostEqual(report["success_rate"], 2 / 3)
        self.assertAlmostEqual(float(rate), 2 / 3)

    def test_incompatible_profile_rejected_before_first_scene(self):
        task = _Task()
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(SandboxError) as error:
            self.evaluate(task, "franka", folder)
        self.assertEqual(error.exception.code, ErrorCode.INVALID_FRAME)
        self.assertEqual(task.scenes, [])

    def test_default_native_budget_and_stop_during_expert_search(self):
        task = _Task()
        create = examiner.make_environment

        def interrupted(args):
            self.assertEqual(args.episodes, 100)
            task.plan_success = False

            def request_stop():
                args.check_stop.notify(signal.SIGINT, None)
                return {"info": {}}

            task.play_once = request_stop
            return create(args)

        with tempfile.TemporaryDirectory() as tmp, patch.object(examiner, "make_environment", interrupted):
            with self.assertRaisesRegex(InterruptedError, "SIGINT"):
                self.evaluate(task, "arx_x5", tmp, episodes=None)
            self.assertFalse((Path(tmp) / "_result.json").exists())
        self.assertEqual(task.scenes, [(100000, 0, ["aloha-agilex"])])
