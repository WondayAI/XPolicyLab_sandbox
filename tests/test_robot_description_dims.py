"""Control widths reported by the session and their legacy arm-only projection."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

from XPolicyLab.utils import process_data as data


class RobotDescriptionDimsTests(unittest.TestCase):
    def test_single_arm_has_no_gripper_field(self):
        robot = {"parts": {"arm": {"joint_dim": 6}}}
        dims = data.get_robot_action_dim_info(robot)
        self.assertEqual(dims, {"arm_dim": [6], "ee_dim": [0]})
        self.assertEqual(data.get_robot_state_schema("joint", dims), {"arm_joint_state": 6})
        self.assertEqual(data.get_robot_state_schema("ee", dims), {"ee_pose": 7})
        self.assertEqual(data.get_action_dim(robot, "joint"), 6)
        self.assertEqual(data.get_action_dim(robot, "ee"), 7)
        actions = data.unpack_robot_state(np.zeros((2, 6)), "joint", dims)
        self.assertEqual([list(action) for action in actions], [["arm_joint_state"]] * 2)

    def test_asymmetric_dual_arm_round_trip(self):
        # Providers may list the right arm first. Legacy vectors always start on the left.
        robot = {"parts": {
            "right_arm": {"joint_dim": 7},
            "right_ee": {"control_dim": 12},
            "left_arm": {"joint_dim": 6},
        }}
        dims = data.get_robot_action_dim_info(robot)
        self.assertEqual(dims, {"arm_dim": [6, 7], "ee_dim": [0, 12]})
        for mode, width in (("joint", 25), ("ee", 26)):
            for source, shape in (("obs", (width,)), ("dataset", (3, width))):
                with self.subTest(mode=mode, source=source):
                    packed = np.arange(np.prod(shape)).reshape(shape)
                    state = data.unpack_robot_state(packed, mode, dims, source)
                    self.assertEqual(list(state), list(data.get_robot_state_schema(mode, dims, source)))
                    self.assertEqual(len(state), 3)
                    np.testing.assert_array_equal(
                        data.pack_robot_state({"state": state}, mode, dims, source), packed,
                    )

    def test_command_width_precedes_readings_and_never_counts_physical_fingers(self):
        robot = {"parts": {"ee": {"joint_names": ["a", "b"]}}}
        actions = {"arm": {"ee_pose": {"shape": [7]}}, "ee": {"joint_state": {"shape": [1]}}}
        states = {"arm": {"joint_state": {"shape": [6]}}, "ee": {"joint_state": {"shape": [2]}}}
        dims = data.get_robot_action_dim_info(robot, action_spec=actions, state_spec=states)
        self.assertEqual(dims, {"arm_dim": [6], "ee_dim": [1]})
        self.assertEqual(robot, {"parts": {"ee": {"joint_names": ["a", "b"]}}})

    def test_pose_only_control_does_not_invent_a_joint_count(self):
        actions = {"arm": {"tcp_pose": {"shape": [7]}}}
        dims = data.get_robot_action_dim_info({}, action_spec=actions)
        self.assertEqual(dims, {"arm_dim": [None], "ee_dim": [0]})
        with self.assertRaisesRegex(ValueError, "joint"):
            data.get_robot_state_schema("joint", dims)

    def test_unknown_and_conflicting_widths_are_errors(self):
        for width in (False, 0, -1, 1.5, "1", None):
            parts = {"arm": {"joint_dim": 6}, "ee": {"control_dim": width}}
            with self.subTest(width=width), self.assertRaisesRegex(ValueError, "control_dim"):
                data.get_robot_action_dim_info({"parts": parts})
        robot = {"parts": {"arm": {"joint_dim": 6}, "ee": {"joint_names": ["f1", "f2"]}}}
        with self.assertRaisesRegex(ValueError, "control_dim"):
            data.get_robot_action_dim_info(robot, state_spec={"ee": {"joint_pos": {"shape": [2]}}})
        with self.assertRaisesRegex(ValueError, "joint_dim"):
            data.get_robot_action_dim_info(
                robot, action_spec={"arm": {"joint_state": {"shape": [5]}}},
            )
        with self.assertRaisesRegex(ValueError, "shape"):
            data.get_robot_action_dim_info({}, action_spec={"arm": {"joint_state": {"shape": [2, 3]}}})

    def test_reject_ambiguous_arm_names(self):
        parts = {"arm": {"joint_dim": 6}, "right_arm": {"joint_dim": 7}}
        with self.assertRaises(ValueError):
            data.get_robot_action_dim_info({"parts": parts})
        with self.assertRaisesRegex(ValueError, "left_ee"):
            data.get_robot_action_dim_info({"parts": {"arm": {"joint_dim": 6}, "left_ee": {}}})

    def test_mobile_controls_cannot_be_silently_omitted_from_total(self):
        robot = {"parts": {"arm": {"joint_dim": 6}, "base": {"kind": "base"}}}
        with self.assertRaisesRegex(ValueError, "action_spec"):
            data.get_action_dim(robot)

    def test_full_action_width_includes_body_and_mobile_base(self):
        sdk = Path(__file__).resolve().parents[1] / "third_party/robosandbox_api/src"
        if not (sdk / "robosandbox_api").exists():
            self.skipTest("Initialize the RoboSandbox SDK submodule")
        with patch.object(sys, "path", [str(sdk), *sys.path]):
            from robosandbox_api import field_spec

            robot = {"parts": {"base": {"kind": "base"}}}
            actions = {"base": {"twist": field_spec(3, mode="velocity")}}
            dims = data.get_robot_action_dim_info(robot, action_spec=actions)
            self.assertEqual(dims, {"arm_dim": [], "ee_dim": []})
            self.assertEqual(data.get_action_dim(robot, action_spec=actions), 3)
            actions["torso"] = {"lift": field_spec(1)}
            actions["arm"] = {"joint_state": field_spec(6)}
            dims = data.get_robot_action_dim_info(robot, action_spec=actions)
            self.assertEqual(dims, {"arm_dim": [6], "ee_dim": [0]})
            self.assertEqual(data.get_action_dim(robot, action_spec=actions), 10)

    def test_nested_width_is_not_overridden_by_a_legacy_vector_mode(self):
        sdk = Path(__file__).resolve().parents[1] / "third_party/robosandbox_api/src"
        if not (sdk / "robosandbox_api").exists():
            self.skipTest("Initialize the RoboSandbox SDK submodule")
        with patch.object(sys, "path", [str(sdk), *sys.path]):
            from robosandbox_api import field_spec, pose_spec

            actions = {"arm": {"joint_state": field_spec(6), "ee_pose": pose_spec("base")}}
            self.assertEqual(data.get_action_dim({}, action_spec=actions), 6)
            with self.assertRaisesRegex(ValueError, "action_spec"):
                data.get_action_dim({}, "ee", action_spec=actions)
            del actions["arm"]["joint_state"]
            self.assertEqual(data.get_action_dim({}, action_spec=actions), 7)

    def test_legacy_config_lookup_still_accepts_keyword(self):
        dims = {"arm_dim": [6], "ee_dim": [1]}
        with patch.object(data, "load_yaml", return_value={"config": {"robot": "test_arm"}}), \
             patch.object(data, "load_json", return_value={"test_arm": dims}):
            self.assertEqual(data.get_robot_action_dim_info(env_cfg_type="legacy"), dims)
            self.assertEqual(data.get_action_dim("legacy"), 7)
            self.assertEqual(data.get_action_dim("legacy", "ee"), 8)
            with self.assertRaises(ValueError):
                data.get_action_dim("legacy", None)
