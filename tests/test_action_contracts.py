"""Regression checks for the shared action contract, without model weights."""

import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from XPolicyLab.policy.MoPA import deploy
from XPolicyLab.utils import action_chunks, process_data
from XPolicyLab.utils.debug_env_client import TestEnv, validate_robot_state_dict
ROOT = Path(__file__).resolve().parents[1]
SINGLE = {"arm_dim": [6], "ee_dim": [1]}
DUAL = {"arm_dim": [6, 6], "ee_dim": [1, 1]}


class ActionContractTests(unittest.TestCase):
    def test_unspecified_action_type_warns_once_and_uses_joint(self):
        env = SimpleNamespace(robot_action_dim_info=SINGLE, deploy_cfg={})
        action = process_data.unpack_robot_state(np.zeros(7), "joint", SINGLE)
        output = io.StringIO()
        with patch.object(action_chunks, "_warned_default_action_type", False), \
             contextlib.redirect_stderr(output):
            action_chunks.validate_action_chunk([action], env)
            action_chunks.validate_action_chunk([action], env)
            action_chunks.validate_action_batch([[action], [action]], 2, env)
            action_chunks.validate_action_batch(np.zeros((2, 1, 7)), 2, env)
        self.assertEqual(output.getvalue().count("[WARN]"), 1)
        self.assertIn("\033[93m", output.getvalue())
        self.assertIn("defaulting to 'joint'", output.getvalue())
        self.assertEqual(env.deploy_cfg, {})
        self.assertFalse(hasattr(env, "action_type"))

    def test_explicit_action_types_do_not_warn_or_change_actions(self):
        for robot in (SINGLE, DUAL):
            for action_type in ("joint", "ee"):
                for source in ("attribute", "config"):
                    with self.subTest(robot=robot, action_type=action_type, source=source):
                        env = SimpleNamespace(robot_action_dim_info=robot, deploy_cfg={})
                        if source == "attribute":
                            env.action_type = action_type
                        else:
                            env.deploy_cfg["action_type"] = action_type
                        width = sum(process_data.get_robot_state_schema(action_type, robot).values())
                        values = np.arange(width, dtype=np.float32)
                        action = process_data.unpack_robot_state(values, action_type, robot)
                        output = io.StringIO()
                        with patch.object(action_chunks, "_warned_default_action_type", False), \
                             contextlib.redirect_stderr(output):
                            action_chunks.validate_action_chunk([action], env)
                            action_chunks.validate_action_batch([[action]], 1, env)
                        self.assertEqual(output.getvalue(), "")
                        np.testing.assert_array_equal(
                            process_data.pack_robot_state({"state": action}, action_type, robot), values,
                        )

    def test_implicit_ee_is_rejected_with_an_actionable_default_warning(self):
        # The chosen contract is explicit ee, including for clients whose
        # native environment can infer control type from action keys.
        env = SimpleNamespace(robot_action_dim_info=SINGLE, deploy_cfg={},
                              get_action_type=lambda action: "ee")
        action = process_data.unpack_robot_state(np.zeros(8), "ee", SINGLE)
        output = io.StringIO()
        with patch.object(action_chunks, "_warned_default_action_type", False), \
             contextlib.redirect_stderr(output):
            with self.assertRaises(KeyError):
                action_chunks.validate_action_chunk([action], env)
            env.deploy_cfg["action_type"] = "ee"
            action_chunks.validate_action_chunk([action], env)
        self.assertEqual(output.getvalue().count("[WARN]"), 1)
        self.assertIn("action_type='ee'", output.getvalue())

    def test_single_arm_aliases_pack_identically_without_mutating_input(self):
        for source_type, suffix, shape in (("obs", "", (6,)), ("dataset", "s", (2, 6))):
            with self.subTest(source_type=source_type):
                arm = np.arange(np.prod(shape)).reshape(shape)
                gripper = np.ones(shape[:-1] + (1,))
                canonical = {f"arm_joint_state{suffix}": arm, f"ee_joint_state{suffix}": gripper}
                legacy = {f"joint_state{suffix}": arm, f"ee_joint_state{suffix}": gripper}
                expected = np.concatenate([arm, gripper], axis=-1)
                for state in (canonical, legacy):
                    packed = process_data.pack_robot_state({"state": state}, "joint", SINGLE, source_type)
                    np.testing.assert_array_equal(packed, expected)
                self.assertIn(f"joint_state{suffix}", legacy)
                self.assertNotIn(f"arm_joint_state{suffix}", legacy)
                unpacked = process_data.unpack_robot_state(expected, "joint", SINGLE, source_type)
                self.assertEqual(set(unpacked), set(canonical))
                for key, value in canonical.items():
                    np.testing.assert_array_equal(unpacked[key], value)

    def test_ambiguous_aliases_are_rejected(self):
        for source_type, suffix in (("obs", ""), ("dataset", "s")):
            state = {f"joint_state{suffix}": np.zeros(6), f"arm_joint_state{suffix}": np.zeros(6),
                     f"ee_joint_state{suffix}": np.zeros(1)}
            with self.subTest(source_type=source_type), self.assertRaisesRegex(ValueError, "Ambiguous"):
                process_data.pack_robot_state({"state": state}, "joint", SINGLE, source_type)


    def test_complete_actions_match_both_robot_and_action_types(self):
        for robot in (SINGLE, DUAL):
            for action_type in ("joint", "ee"):
                with self.subTest(robot=robot, action_type=action_type):
                    width = sum(robot["arm_dim"]) if action_type == "joint" else 7 * len(robot["arm_dim"])
                    values = np.arange(width + sum(robot["ee_dim"]), dtype=np.float32)
                    action = process_data.unpack_robot_state(values, action_type, robot)
                    validate_robot_state_dict(action, robot, action_type)
                    np.testing.assert_array_equal(
                        process_data.pack_robot_state({"state": action}, action_type, robot), values
                    )
        validate_robot_state_dict({"joint_state": [0] * 6, "ee_joint_state": [0]}, SINGLE)

    def test_websocket_loop_rejects_invalid_chunks_before_taking_any_step(self):
        action = {"arm_joint_state": np.zeros(6), "ee_joint_state": np.zeros(1)}
        for batch, chunks in (
            (False, []), (True, []), (True, [[], []]),
            (True, [[action]]), (True, [[action], [action], [action]]),
            (True, [[action, action], [action]]), (True, [[action], [action, action]]),
        ):
            with self.subTest(batch=batch, lengths=[len(chunk) for chunk in chunks]):
                env = Mock()
                env.is_episode_end.side_effect = [False, True]
                env.get_running_env_idx_list.return_value = [0, 1]
                client = Mock()
                client.call.return_value = chunks
                loop = deploy.eval_one_episode_batch if batch else deploy.eval_one_episode
                with self.assertRaisesRegex(ValueError, "chunk"):
                    loop(env, client)
                env.take_action.assert_not_called()
                env.take_action_batch.assert_not_called()

    def test_invalid_actions_cannot_pass_debug_validation(self):
        valid = {"arm_joint_state": np.zeros(6), "ee_joint_state": np.zeros(1)}
        invalid = [
            {}, {"arm_joint_state": np.zeros(6)},
            dict(valid, unexpected=[0]),
            dict(valid, arm_joint_state=np.zeros(7)),
            dict(valid, arm_joint_state=np.zeros((1, 6))),
            dict(valid, arm_joint_state=np.full(6, np.nan)),
            dict(valid, arm_joint_state=np.full(6, np.inf)),
            dict(valid, arm_joint_state=["0"] * 6),
            dict(valid, arm_joint_state=np.zeros(6, dtype=complex)),
            dict(valid, arm_joint_state=np.zeros(6, dtype=bool)),
        ]
        for index, action in enumerate(invalid):
            with self.subTest(index=index), self.assertRaises((TypeError, ValueError, KeyError)):
                validate_robot_state_dict(action, SINGLE)
        with self.assertRaises(KeyError):
            validate_robot_state_dict(valid, SINGLE, "ee")

    def test_failed_single_or_batch_actions_do_not_advance_debug_steps(self):
        # Avoid connecting a client: exercise the actual action boundary.
        env = TestEnv.__new__(TestEnv)
        env.robot_action_dim_info = SINGLE
        env.action_type = "joint"
        env.episode_step = 0
        env.episode_step_limit = 20
        valid = {"arm_joint_state": np.zeros(6), "ee_joint_state": np.zeros(1)}
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(KeyError):
                env.take_action({})
            with self.assertRaises(ValueError):
                env.take_action(dict(valid, arm_joint_state=np.full(6, np.nan)))
            with self.assertRaises(KeyError):
                env.take_action_batch([valid, {}], [0, 1])
            with self.assertRaises(ValueError):
                env.take_action_batch([], [])
            with self.assertRaises(ValueError):
                env.take_action_batch([valid], [0, 1])
            self.assertEqual(env.episode_step, 0)
            env.take_action(valid)
            env.take_action_batch([valid, valid], [0, 1])
            self.assertEqual(env.episode_step, 2)



    def test_python_shell_and_packed_widths_agree(self):
        # Both metadata files deliberately describe the same synthetic robots.
        robots = {"single": SINGLE, "dual": DUAL}
        with tempfile.TemporaryDirectory() as directory:
            metadata = Path(directory) / "XPolicyLab/utils/robot/_robot_info.json"
            metadata.parent.mkdir(parents=True)
            metadata.write_text(json.dumps(robots))
            env = dict(os.environ, PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", ""))
            for name, robot in robots.items():
                with patch.object(process_data, "load_yaml", return_value={"config": {"robot": name}}), \
                     patch.object(process_data, "load_json", return_value=robots):
                    for action_type, expected in (("joint", 7 if name == "single" else 14),
                                                  ("ee", 8 if name == "single" else 16)):
                        with self.subTest(robot=name, action_type=action_type):
                            self.assertEqual(process_data.get_action_dim(name, action_type), expected)
                            shell = subprocess.run(
                                ["bash", str(ROOT / "utils/get_action_dim.sh"), directory, name, action_type],
                                env=env, check=True, capture_output=True, text=True,
                            )
                            self.assertEqual(int(shell.stdout), expected)
                            self.assertEqual(sum(process_data.get_robot_state_schema(action_type, robot).values()), expected)
                    self.assertEqual(process_data.get_action_dim(name), sum(robot["arm_dim"]) + sum(robot["ee_dim"]))
                    with self.assertRaises(ValueError):
                        process_data.get_action_dim(name, "invalid")
            invalid = subprocess.run(
                ["bash", str(ROOT / "utils/get_action_dim.sh"), directory, "single", "invalid"],
                env=env, capture_output=True, text=True,
            )
            self.assertNotEqual(invalid.returncode, 0)


if __name__ == "__main__":
    unittest.main()
