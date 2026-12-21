"""Regression tests for the policy-controlled RoboSandbox loop."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

SDK = Path(__file__).resolve().parents[1] / "third_party/robosandbox_api"
if not (SDK / "src/robosandbox_api/__init__.py").is_file():
    raise unittest.SkipTest("Initialize the RoboSandbox SDK submodule")
if str(SDK) not in sys.path:
    sys.path.insert(0, str(SDK))

from XPolicyLab.evaluation import EnvManager, PolicyManager
from XPolicyLab.policy.demo_policy.deploy import eval_one_episode
from XPolicyLab.policy.demo_policy.model import Model
from demos.provider.mock_robot import DemoSourceRobotEnv
from robosandbox_api import SandboxError, flatten_action, hold_action
from robosandbox_api.access import link_session


class DemoLoopTests(unittest.TestCase):
    def setUp(self):
        provider = DemoSourceRobotEnv()
        self.addCleanup(provider.close)
        provider.create_session(tasks="align_blocks", num_envs=2, max_steps=3)
        provider.reset()
        link = link_session(env=provider)
        self.addCleanup(link.close)
        self.env = EnvManager(link)
        self.policy = PolicyManager(Model, {}, self.env)
        self.addCleanup(self.policy.close)
        self.frames = self.env.get_obs()["observations"]

    def test_demo_rejects_unknown_deployment_keys_even_if_null(self):
        for key in ("action_type", "obsolete"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                PolicyManager(Model, {key: None}, self.env)

    def test_default_prediction_uses_only_buffered_slots_in_order(self):
        self.frames[1]["state"]["left_ee"]["joint_state"][0] = 0.25
        self.policy.update_obs(self.frames[::-1], [1, 0])
        chunks = self.policy.get_action()
        self.assertEqual([c[0]["left_ee"]["joint_state"][0] for c in chunks], [0.25, 1.0])
        self.policy.update_obs(self.frames[1:], [1])
        self.assertEqual(len(self.policy.get_action()), 1)
        self.policy.reset()
        self.assertEqual(self.policy.get_action(), [])

    def test_hold_width_follows_available_readings(self):
        self.assertEqual(self.policy.model.action_dim, 14)
        for arm in ("left_arm", "right_arm"):
            del self.frames[1]["state"][arm]["joint_state"]
        self.policy.update_obs(self.frames)
        for slot, field, width in ((0, "joint_state", 14), (1, "ee_pose", 16)):
            action = self.policy.get_action([slot])[0][0]
            for arm in ("left_arm", "right_arm"):
                self.assertEqual(list(action[arm]), [field])
            self.assertEqual(flatten_action(action, self.env.action_spec).size, width)
            self.assertEqual(self.policy.model.action_dim, width)
        self.policy.get_action()
        self.assertIsNone(self.policy.model.action_dim)
        self.policy.reset()
        self.assertEqual(self.policy.get_action(), [])
        self.assertEqual(self.policy.model.action_dim, 14)

    def test_hold_rejects_conflicting_joint_order_before_motion(self):
        cfg = self.env.model_metadata()
        joint = cfg["action_spec"]["left_arm"]["joint_state"]
        joint["names"] = list(reversed(joint["names"]))
        model = Model(cfg)
        model.update_obs([dict(self.frames[0], env_idx=0)])
        with self.assertRaisesRegex(ValueError, "joint order"):
            model.get_action([0])
        self.assertEqual(self.env.step_counts, [0, 0])

    def test_hold_allows_unused_joint_order_conflict_when_using_ee_pose(self):
        cfg = self.env.model_metadata()
        for arm in ("left_arm", "right_arm"):
            joint = cfg["action_spec"][arm]["joint_state"]
            joint["names"] = list(reversed(joint["names"]))
        model = Model(cfg)
        obs = dict(self.frames[0], env_idx=0)
        obs["state"] = {
            part: {k: v for k, v in fields.items() if not (part in ("left_arm", "right_arm") and k == "joint_state")}
            for part, fields in obs["state"].items()
        }
        model.update_obs([obs])
        action = model.get_action([0])[0][0]
        self.assertEqual(list(action["left_arm"]), ["ee_pose"])
        self.assertEqual(list(action["right_arm"]), ["ee_pose"])

    def test_malformed_chunks_never_advance_the_environment(self):
        a = hold_action(self.frames[0], self.env.action_spec)
        for chunks in (None, [], [[a]], [[], []], [[a], [a, a]], [[a, a], [a]], [[a], a]):
            with self.subTest(chunks=chunks), patch.object(
                self.policy, "get_action", side_effect=[chunks, AssertionError("unexpected retry")]
            ), self.assertRaises(ValueError):
                eval_one_episode(self.env, self.policy)
            self.assertEqual(self.env.step_counts, [0, 0])

    def test_invalid_later_action_rejects_whole_prediction(self):
        first, second = [hold_action(obs, self.env.action_spec) for obs in self.frames]
        invalid = hold_action(self.frames[1], self.env.action_spec)
        invalid["right_arm"]["joint_state"][0] = np.nan
        with patch.object(self.policy, "get_action", return_value=[[first, first], [second, invalid]]):
            with self.assertRaises(SandboxError):
                eval_one_episode(self.env, self.policy)
        self.assertEqual(self.env.step_counts, [0, 0])

    def test_twin_rejects_mixed_arm_fields_in_second_step_before_motion(self):
        self.env.bench_name = "RoboTwin"
        a, b = [hold_action(obs, self.env.action_spec) for obs in self.frames]
        mixed = {**b, "left_arm": {"ee_pose": self.frames[1]["state"]["left_arm"]["ee_pose"]}}
        with patch.object(self.policy, "get_action", return_value=[[a, a], [b, mixed]]):
            with self.assertRaisesRegex(ValueError, "RoboTwin"):
                eval_one_episode(self.env, self.policy)
        self.assertEqual(self.env.step_counts, [0, 0])

    def test_twin_holds_both_poses_when_one_arm_lacks_joint_readings(self):
        self.env.bench_name = "RoboTwin"
        manager = PolicyManager(Model, {}, self.env)
        self.addCleanup(manager.close)
        del self.frames[1]["state"]["left_arm"]["joint_state"]
        manager.update_obs(self.frames[1:], [1])
        for action in manager.get_action()[0]:
            for arm in ("left_arm", "right_arm"):
                self.assertEqual(list(action[arm]), ["ee_pose"])
        self.assertEqual(manager.model.action_dim, 16)
        del self.frames[1]["state"]["right_arm"]["ee_pose"]
        with self.assertRaises(ValueError):
            manager.get_action()

    def test_skipped_active_slot_aborts_without_retry(self):
        with patch.object(self.env, "take_action", side_effect=[
            {"executed": [True, False]}, AssertionError("unexpected next step")
        ]), self.assertRaisesRegex(RuntimeError, "1"):
            eval_one_episode(self.env, self.policy)
