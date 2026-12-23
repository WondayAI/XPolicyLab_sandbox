"""The Codex_Harness policy on a robot in memory, with a scripted Codex.

The scripted Codex speaks the same JSON lines over stdio as ``codex
app-server``. No simulator, Codex login or network is needed.
"""

from contextlib import contextmanager, redirect_stdout
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import textwrap
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "third_party/robosandbox_api/src/robosandbox_api/__init__.py").is_file():
    raise unittest.SkipTest("Initialize the RoboSandbox SDK submodule")

from XPolicyLab.evaluation import EnvManager
from XPolicyLab.evaluation.runner import PolicyRunner, load_config
from XPolicyLab.policy.Codex_Harness import app_server
from XPolicyLab.policy.Codex_Harness.settings import DEPLOYMENT_KEYS, Settings
from XPolicyLab.policy.Codex_Harness.tools import SandboxTools
from XPolicyLab.sandbox_api import (
    DATA_FORMAT_VERSION,
    PROTOCOL_VERSION,
    BaseEnv,
    ErrorCode,
    SandboxError,
    check_action,
    gripper_spec,
    joint_spec,
    pose_spec,
)
from XPolicyLab.utils.process_data import decode_image_bit
from robosandbox_api.access import link_session

POLICY = ROOT / "policy/Codex_Harness"

# Lists one model for ``debug models``. As an app-server it records how it was
# started (its switches, its process, whether its home holds a login, its
# environment) and what it receives in codex.jsonl next to it, then plays the
# steps in steps.json there: a tool call per step, each followed by the
# thread's usage as Codex reports it after a request. The step "fail" fails the
# turn and "stall" makes it stop reading after its tool call. With no steps left
# it ends the turn. An interrupt ends it too.
# A thread that is not ephemeral gets a rollout file in $CODEX_HOME, like Codex's.
FAKE_APP_SERVER = textwrap.dedent(
    """
    import json, os, sys, time

    args = sys.argv[1:]
    if args[-2:] == ["debug", "models"]:
        print(json.dumps({"models": [{"slug": "test-model", "tool_mode": "code_mode_only",
                                      "multi_agent_version": "v2", "apply_patch_tool_type": "freeform"}]}))
        sys.exit(0)
    print("fake app-server started", file=sys.stderr, flush=True)
    here = os.path.dirname(os.path.abspath(__file__))
    steps = json.load(open(os.path.join(here, "steps.json")))
    log = open(os.path.join(here, "codex.jsonl"), "a")
    log.write(json.dumps({"kind": "started", "value": {
        "args": args,
        "pid": os.getpid(),
        "login": os.path.exists(os.path.join(os.environ["CODEX_HOME"], "auth.json")),
        "env": dict(os.environ),
    }}) + "\\n")
    log.flush()
    state = {"waiting": False, "requests": 0, "done": False, "rollout": None}

    def send(message):
        sys.stdout.write(json.dumps(message) + "\\n")
        sys.stdout.flush()

    def record(kind, value):
        log.write(json.dumps({"kind": kind, "value": value}) + "\\n")
        log.flush()

    def keep(item):
        if state["rollout"]:
            with open(state["rollout"], "a") as stream:
                stream.write(json.dumps(item) + "\\n")

    def complete(status):
        state["done"] = True
        send({"method": "turn/completed", "params": {"turn": {"id": "turn-1", "status": status}}})

    def play():
        if steps and not state["done"]:
            step = steps.pop(0)
            if step.get("fail"):
                return complete("failed")
            for item in step.get("says", []):
                send({"method": "item/completed", "params": {"item": item}})
            state["waiting"] = True
            send({"id": 500 + len(steps), "method": "item/tool/call",
                  "params": {"tool": step["tool"], "arguments": step.get("arguments", {})}})
            if step.get("stall"):
                time.sleep(60)
        elif not state["done"]:
            complete("completed")

    for line in sys.stdin:
        message = json.loads(line)
        method = message.get("method")
        if method is None and "result" in message and state["waiting"]:
            record("reply", message["result"])
            keep({"type": "function_call_output", "output": message["result"]})
            state["waiting"] = False
            state["requests"] += 1
            n = state["requests"]
            send({"method": "thread/tokenUsage/updated", "params": {"threadId": "th", "tokenUsage": {
                "total": {"inputTokens": 1000 * n, "cachedInputTokens": 800 * (n - 1),
                          "outputTokens": 10 * n, "totalTokens": 1010 * n}}}})
            play()
        elif method is not None and "id" in message:
            record(method, message["params"])
            if method == "turn/interrupt":
                send({"id": message["id"], "result": {}})
                if not state["done"]:
                    complete("interrupted")
            elif method == "thread/start":
                if message["params"].get("ephemeral") is False:
                    folder = os.path.join(os.environ["CODEX_HOME"], "sessions", "2026", "12", "19")
                    os.makedirs(folder)
                    state["rollout"] = os.path.join(folder, "rollout-2026-12-19T00-00-00-th.jsonl")
                    keep({"type": "session_meta", "id": "th"})
                send({"id": message["id"], "result": {
                    "thread": {"id": "th", "path": state["rollout"]}, "model": "test-model"}})
            elif method == "initialize":
                send({"id": message["id"], "result": {"userAgent": "test/0.0.0"}})
            else:
                send({"id": message["id"], "result": {"turn": {"id": "turn-1"}}})
                if method == "turn/start":
                    play()
    """
)

LEFT_POSE = [0.35, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0]
RIGHT_POSE = [0.35, -0.2, 0.3, 1.0, 0.0, 0.0, 0.0]


SIDES = {"left": LEFT_POSE, "right": RIGHT_POSE}


class RecordingRobot(BaseEnv):
    """Two arms with open grippers and a camera, keeping every chunk it runs.

    An arm reaches an ee_pose target at once and stays there, unless it is in
    ``blocked``. Joints and grippers stay put. ``refuse_at`` refuses the action
    of that step number before it moves, and ``report_blocked`` reports the
    arms in ``blocked`` at every step. ``chunked = False`` turns
    take_action_chunk off; ``crash`` makes the next chunk fail, and
    ``blind`` every get_obs. ``cut`` runs only that many steps of each chunk.
    ``skip`` lets single steps pass without executing them. The score is the
    share of the step budget that was used.
    """

    def __init__(self) -> None:
        super().__init__()
        self.chunks: list[list] = []
        self.blocked: set[str] = set()
        self.report_blocked = self.crash = self.blind = self.skip = False
        self.chunked, self.instruction = True, "Execute align_blocks"
        self.refuse_at: int | None = None
        self.cut: int | None = None

    def capabilities(self):
        return {"api_version": PROTOCOL_VERSION, "task_ids": ["align_blocks"], "max_slots": 1,
                "supports_get_obs": True, "supports_action_chunk": True}

    def _build_task_spec(self, task_name, env_cfg_type=None):
        joints = {side: [f"{side}_joint{i}" for i in range(1, 7)] for side in SIDES}
        parts, state, action = {}, {}, {}
        for side, names in joints.items():
            arm, gripper = f"{side}_arm", f"{side}_ee"
            parts[arm] = {"kind": "arm", "joint_names": names, "ee_link": f"{side}_link6"}
            parts[gripper] = {"kind": "gripper", "joint_names": [f"{side}_finger"]}
            state[arm] = {"joint_state": joint_spec(names, source="measured"),
                          "ee_pose": pose_spec("base", source="estimated")}
            state[gripper] = {"joint_state": gripper_spec(source="measured")}
            action[arm] = {"joint_state": joint_spec(names, mode="absolute", bounds=[-3.14, 3.14]),
                           "ee_pose": pose_spec("base", mode="absolute")}
            action[gripper] = {"joint_state": gripper_spec(mode="absolute")}
        return {
            "data_format_version": DATA_FORMAT_VERSION, "task_name": task_name,
            "bench_name": "MockRobot", "env_cfg_type": "two_arms", "instruction": f"Execute {task_name}", "max_steps": 4,
            "metadata": {
                "frequency_hz": 10.0,
                "robot_spec": {"name": "two_arms", "embodiment": "dual_arm", "is_mobile": False,
                               "base_link": "base_link", "parts": parts},
                "state_spec": state, "action_spec": action,
                "camera_spec": {"cam_head": {"sensor_type": "camera", "shape": [24, 24, 3]}},
            },
        }

    def _on_create_session(self, params):
        spec = self._build_task_spec(params["tasks"])
        self.action_fields = spec["metadata"]["action_spec"]
        self.limit = spec["max_steps"] = params.get("max_steps", spec["max_steps"])
        return {"num_envs": 1, "task_specs": [spec], "max_steps_per_env": [self.limit]}

    def _on_reset(self, session_id, params):
        self.steps, self.poses = 0, dict(SIDES)
        return {"observations": [self._observation()]}

    def _observation(self):
        image = np.zeros((24, 24, 3), dtype=np.uint8)
        image[:, :8, 0], image[:, 8:16, 1], image[:, 16:, 2] = 180, 120, 60
        state = {}
        for side, pose in self.poses.items():
            state[f"{side}_arm"] = {"joint_state": np.zeros(6), "ee_pose": np.array(pose)}
            state[f"{side}_ee"] = {"joint_state": np.ones(1)}
        return {"data_format_version": DATA_FORMAT_VERSION, "instruction": self.instruction,
                "time": {"timestamp_ns": time.time_ns()}, "vision": {"cam_head": {"color": image}},
                "state": state}

    def _on_get_obs(self, session_id, *, batch_id=None, env_ids=None):
        if self.blind:
            raise SandboxError(ErrorCode.SIMULATOR_CRASHED, "the renderer is gone")
        return {"observations": [self._observation()], **self._status()}

    def _status(self):
        return {"step_counts": [self.steps], "dones": [self.steps >= self.limit]}

    def _on_take_action(self, session_id, actions, *, batch_id=None, env_ids=None):
        action = check_action(actions[0], self.action_fields)
        if self.steps + 1 == self.refuse_at:
            raise SandboxError(ErrorCode.INVALID_ACTION, "Inverse kinematics failed")
        if self.skip:
            return {"observations": [self._observation()], **self._status(), "executed": [False]}
        self.steps += 1
        for side in SIDES:
            if "ee_pose" in action[f"{side}_arm"] and f"{side}_arm" not in self.blocked:
                self.poses[side] = action[f"{side}_arm"]["ee_pose"]
        result = {"observations": [self._observation()], **self._status()}
        if self.report_blocked:
            details = {"env_id": 0, "step": self.steps, "parts": sorted(self.blocked), "reason": "ik_failed"}
            result["info"] = [
                {"code": "TargetNotApplied", "message": "Inverse kinematics failed", "details": details}
            ]
        return result

    def _on_take_action_chunk(self, session_id, action_chunks, *, batch_id=None, env_ids=None):
        if self.crash:
            raise SandboxError(ErrorCode.SIMULATOR_CRASHED, "physics became unstable")
        if not self.chunked:
            raise SandboxError(ErrorCode.UNSUPPORTED_OPERATION, "no take_action_chunk")
        self.chunks.append(action_chunks[0])
        ran, info = 0, []
        for action in action_chunks[0][: self.cut]:
            if self.steps < self.limit:
                info += self._on_take_action(session_id, [action]).get("info", [])
                ran += 1
        return {"observations": [self._observation()], **self._status(),
                "executed_steps": [ran], "cancelled": False, "info": info}

    def _on_score(self, session_id, *, batch_id=None, final_check=False, env_ids=None):
        score, success = self.steps / self.limit, self.steps >= self.limit
        breakdown = {"total": score, "progress": score, "success": success, "goal_success": success}
        return {"scores": [score], "goal_success": [success], "reward_breakdown": [breakdown], **self._status()}

    def _on_finish(self, session_id, *, batch_id=None):
        result = self._on_score(session_id)
        summary = {"num_envs": 1, "mean_score": result["scores"][0], "success_rate": float(result["goal_success"][0])}
        return {**result, "summary": summary}


def settings(**values):
    """The settings of deploy.yml, with ``values`` in place of its own."""
    config = {**load_config(POLICY / "deploy.yml", "Codex_Harness"), **values}
    return Settings.from_deployment(config)


@contextmanager
def episode(max_steps=4, **values):
    """A robot with a reset episode, and the policy's tools on it."""
    env = RecordingRobot()
    try:
        env.create_session(
            tasks="align_blocks", max_steps=max_steps, auto_reset=False, terminate_on_success=False
        )
        env.reset(seeds=[0])
        with link_session(env=env) as link:
            yield env, SandboxTools(EnvManager(link), settings(**values))
    finally:
        env.close()


def act(tools, *waypoints, **arguments):
    """The result of a take_action call with ``(action, steps)`` waypoints."""
    given = [{"action": action, "steps": steps} for action, steps in waypoints]
    return tools.call("take_action", {"waypoints": given, **arguments})[0]


class ToolTests(unittest.TestCase):
    def test_tools_are_named_after_the_sandbox_calls_and_state_the_limits(self):
        with episode(max_waypoints=2, max_steps_per_call=50) as (_, tools):
            self.assertEqual([spec["name"] for spec in tools.specs],
                             ["get_doc", "get_robot_description", "get_obs", "take_action", "finish"])
            schema = tools.specs[3]["inputSchema"]["properties"]
            self.assertEqual(schema["waypoints"]["maxItems"], 2)
            self.assertEqual(schema["waypoints"]["items"]["properties"]["steps"]["maximum"], 50)
            self.assertIn("at most 2 waypoints and 50 steps", tools.specs[3]["description"])
            self.assertEqual(schema["get_obs"], tools.specs[2]["inputSchema"])

    def test_reading_tools_show_the_environment(self):
        with episode(max_steps=3) as (_, tools):
            self.assertEqual(tools.task, "Execute align_blocks")
            doc, images = tools.call("get_doc", {})
            self.assertIn("### Action", doc)
            self.assertNotIn("## Calls", doc)
            self.assertEqual(images, {})
            robot, _ = tools.call("get_robot_description", {})
            self.assertEqual(robot["parts"]["left_arm"]["ee_link"], "left_link6")
            observed, images = tools.call("get_obs", {})
            self.assertEqual(observed["state"]["left_arm"]["ee_pose"], LEFT_POSE)
            self.assertEqual(observed["steps"], {"used": 0, "limit": 3, "remaining": 3})
            self.assertFalse(observed["done"])
            self.assertEqual(images["cam_head"][:2], b"\xff\xd8")
            refused, images = tools.call("get_obs", {"cameras": ["cam_top"]})
            self.assertEqual((refused["error"]["code"], images), ("BAD_ARGUMENTS", {}))

    def test_images_keep_their_colors_at_the_set_quality(self):
        with episode() as (_, tools), episode(jpeg_quality=5) as (_, coarse):
            jpeg = tools.call("get_obs", {})[1]["cam_head"]
            self.assertLess(len(coarse.call("get_obs", {})[1]["cam_head"]), len(jpeg))
        rgb = decode_image_bit(jpeg)
        # The robot's image is red on the left, green in the middle and blue on the right.
        self.assertEqual([int(rgb[12, x].argmax()) for x in (3, 12, 20)], [0, 1, 2])

    def test_each_waypoint_is_one_chunk_that_holds_the_parts_left_out(self):
        lowered = [0.35, 0.2, 0.0, 1.0, 0.0, 0.0, 0.0]
        with episode() as (env, tools):
            result = act(tools, ({"left_arm": {"ee_pose": lowered}, "left_ee": {"joint_state": [0.0]}}, 2), ({}, 1))
            (first, second), (last,) = env.chunks
            self.assertEqual(first, second)
            self.assertEqual(last, second)
            self.assertEqual(first["left_arm"], {"ee_pose": lowered})
            # The other arm follows the control field of the given one.
            self.assertEqual(first["right_arm"], {"ee_pose": RIGHT_POSE})
            self.assertEqual(first["right_ee"], {"joint_state": [1.0]})
            self.assertEqual(result["executed_steps"], 3)
            self.assertEqual(result["steps"], {"used": 3, "limit": 4, "remaining": 1})
            self.assertNotIn("success", result)

    def test_take_action_adds_the_images_of_get_obs_when_asked(self):
        hold = {"waypoints": [{"action": {}, "steps": 1}]}
        with episode() as (env, tools):
            self.assertEqual(tools.call("take_action", hold)[1], {})
            seen, images = tools.call("take_action", {**hold, "get_obs": {}})
            self.assertEqual((list(images), seen["steps"]["used"]), (["cam_head"], 2))
            for request in ({"cameras": ["cam_top"]}, {"camera": ["cam_head"]}, ["cam_head"]):
                refused, images = tools.call("take_action", {**hold, "get_obs": request})
                self.assertEqual((refused["error"]["code"], images), ("BAD_ARGUMENTS", {}))
            self.assertEqual(len(env.chunks), 2)

    def test_an_environment_without_chunks_gets_one_action_per_step(self):
        with episode() as (env, tools):
            env.chunked = False
            result = act(tools, ({}, 2))
            self.assertNotIn("error", result)
            self.assertEqual((result["executed_steps"], env.chunks), (2, []))

    def test_a_gripper_left_out_keeps_its_target_in_later_calls(self):
        raised = [0.35, -0.2, 0.9, 1.0, 0.0, 0.0, 0.0]
        with episode() as (env, tools):
            env.blocked = {"right_arm"}
            closed = act(tools, ({"left_ee": {"joint_state": [0.0]}, "right_arm": {"ee_pose": raised}}, 1))
            # The gripper stops above its target, as around an object.
            self.assertEqual(closed["arrival"]["left_ee"], {"joint_state": {"target": [0.0], "reading": [1.0]}})
            act(tools, ({"left_arm": {"ee_pose": LEFT_POSE}}, 1))
            (lift,) = env.chunks[1]
            self.assertEqual(lift["left_ee"], {"joint_state": [0.0]})
            # The right arm never reached its target, which is not sent again.
            self.assertEqual(lift["right_arm"], {"ee_pose": RIGHT_POSE})

    def test_arrival_shows_a_target_that_the_environment_skipped(self):
        turned = [0.35, 0.23, 0.34, np.cos(np.pi / 8), 0.0, 0.0, np.sin(np.pi / 8)]
        with episode() as (env, tools):
            env.blocked = {"left_arm"}
            result = act(tools, ({"left_arm": {"ee_pose": turned}}, 1))
            self.assertNotIn("error", result)
            self.assertEqual(result["arrival"]["left_arm"],
                             {"ee_pose": {"position_error_mm": 50.0, "rotation_error_deg": 45.0}})
            self.assertNotIn("right_arm", result["arrival"])
            result = act(tools, ({"right_arm": {"joint_state": [0.0, 0.1, -0.2, 0.0, 0.0, 0.0]}}, 1))
            self.assertEqual(result["arrival"]["right_arm"], {"joint_state": {"largest_error": 0.2, "unit": "rad"}})

    @unittest.skipUnless(hasattr(ErrorCode, "TARGET_NOT_APPLIED"), "This SDK does not report skipped targets")
    def test_reported_problems_name_the_part_and_its_steps(self):
        with episode() as (env, tools):
            env.blocked, env.report_blocked = {"left_arm"}, True
            (problem,) = act(tools, ({}, 1), ({"left_arm": {"ee_pose": RIGHT_POSE}}, 2))["info"]
            self.assertEqual((problem["code"], problem["parts"]), ("TargetNotApplied", ["left_arm"]))
            self.assertEqual(problem["steps"], {"first": 1, "last": 3, "count": 3})

    def test_a_changed_instruction_comes_with_the_next_result(self):
        with episode() as (env, tools):
            self.assertNotIn("instruction", act(tools, ({}, 1)))
            env.instruction = "Now open the gripper"
            self.assertEqual(act(tools, ({}, 1))["instruction"], "Now open the gripper")

    def test_a_refused_waypoint_returns_the_error_with_the_steps_before_it(self):
        for chunked in (True, False):
            with self.subTest(chunked=chunked), episode() as (env, tools):
                env.chunked, env.refuse_at = chunked, 2
                refused = act(tools, ({}, 1), ({}, 1), ({}, 1))
                self.assertEqual(refused["error"]["code"], "InvalidAction")
                self.assertTrue(refused["error"]["message"].startswith("waypoints[1]: "))
                self.assertEqual((refused["executed_steps"], refused["steps"]["used"]), (1, 1))
                self.assertEqual(len(env.chunks), 2 if chunked else 0)
                env.refuse_at = None
                self.assertEqual(act(tools, ({}, 1))["steps"]["used"], 2)

    def test_a_waypoint_cut_short_stops_the_call(self):
        with episode() as (env, tools):
            env.cut = 1
            result = act(tools, ({}, 2), ({}, 2))
            self.assertEqual(result["error"]["code"], "WAYPOINT_CUT_SHORT")
            self.assertEqual((result["executed_steps"], len(env.chunks), result["done"]), (1, 1, False))

    def test_the_episode_ends_at_the_step_budget(self):
        with episode() as (env, tools):
            result = act(tools, ({}, 3), ({}, 3), ({}, 3))
            self.assertEqual((result["executed_steps"], result["done"], tools.ended), (4, True, True))
            self.assertIn("Later waypoints not sent: 1.", result["error"]["message"])
            self.assertEqual(len(env.chunks), 2)

    def test_bad_waypoints_are_returned_and_nothing_moves(self):
        cases = [
            ([{"action": {"left_arm": {"joint_state": [0.0] * 6, "ee_pose": LEFT_POSE}}, "steps": 2}],
             "mutually exclusive"),
            ([{"action": {}, "steps": 1}, {"action": {"left_ee": {"joint_state": [0.0, 1.0]}}, "steps": 2}],
             "waypoints[1].action: action/left_ee/joint_state expects shape [1], got [2]"),
            ([{"action": {"left_ee": {"pose": LEFT_POSE}}, "steps": 1}], "unexpected action paths"),
            ([{"action": {"left_arm": None}, "steps": 1}], "waypoints[0].action.left_arm must be"),
            ([{"action": {"left_arm": {}}, "steps": 1}], "waypoints[0].action.left_arm must be"),
            ([{"action": {"left_arm": {"ee_pose": [0.3, 0.2, 0.3, 0.0, 0.0, 0.0, 0.0]}}, "steps": 2}],
             "left_arm/ee_pose has no rotation"),
            ([{"action": {"left_ee": {"joint_state": [1.5]}}, "steps": 2}], "must lie within [0.0, 1.0]"),
            ([{"action": {}, "steps": 150}, {"action": {}, "steps": 60}], "at most 200"),
            ([{"action": {}, "steps": 0}], "positive integer"),
            ([{"steps": 1}], "waypoints[0].action must be an object"),
            ([{"action": {}, "steps": 2, "speed": 1}], "does not take ['speed']"),
            ([], "1 to 20 waypoints"),
        ]
        with episode() as (env, tools):
            for waypoints, message in cases:
                with self.subTest(message=message):
                    refused, _ = tools.call("take_action", {"waypoints": waypoints})
                    self.assertEqual(refused["error"]["code"], "BAD_ARGUMENTS")
                    self.assertIn(message, refused["error"]["message"])
            self.assertEqual((env.chunks, tools.steps()["used"]), ([], 0))

    def test_a_simulator_failure_is_raised(self):
        with episode() as (env, tools):
            env.crash = True
            with self.assertRaises(SandboxError):
                act(tools, ({}, 1))

    def test_a_failed_reading_between_waypoints_is_no_mistake_of_the_model(self):
        with episode() as (env, tools):
            chunk = env._on_take_action_chunk

            def then_blind(*args, **kwargs):
                env.blind = True
                return chunk(*args, **kwargs)

            env._on_take_action_chunk = then_blind
            # The second waypoint needs a reading: the right arm follows the left one to ee_pose.
            joints, pose = {"joint_state": [0.0] * 6}, {"ee_pose": LEFT_POSE}
            with self.assertRaises(SandboxError):
                act(tools, ({"left_arm": joints, "right_arm": joints}, 1), ({"left_arm": pose}, 1))

    def test_a_skipped_single_step_stops_the_call(self):
        with episode() as (env, tools):
            env.chunked, env.skip = False, True
            with patch.object(env, "_on_take_action", wraps=env._on_take_action) as sent:
                result = act(tools, ({}, 3))
            self.assertEqual((result["error"]["code"], result["executed_steps"]), ("WAYPOINT_CUT_SHORT", 0))
            self.assertEqual(sent.call_count, 1)

    def test_the_final_hold_uses_up_the_budget_and_keeps_the_grip(self):
        with episode(max_steps=9, max_steps_per_call=4) as (env, tools):
            act(tools, ({"left_ee": {"joint_state": [0.0]}, "left_arm": {"ee_pose": RIGHT_POSE}}, 1))
            tools.call("finish", {"status": "done", "summary": "ok"})
            tools.hold_to_end()
            self.assertEqual([len(chunk) for chunk in env.chunks], [1, 4, 4])
            self.assertTrue(tools.env.is_done)
            held = [action for chunk in env.chunks[1:] for action in chunk]
            self.assertTrue(all(action == held[0] for action in held))
            self.assertEqual(held[0]["left_ee"], {"joint_state": [0.0]})
            tools.hold_to_end()  # nothing is left to run
            self.assertEqual(len(env.chunks), 3)


FINISH = {"tool": "finish", "arguments": {"status": "done", "summary": "ok"}}


class CodexTestCase(unittest.TestCase):
    """A scripted Codex with a login, and a folder for the records."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.work = Path(folder.name)
        self.records = self.work / "records"
        self.codex = self.work / "fake-codex"
        self.codex.write_text(f"#!{sys.executable}\n{FAKE_APP_SERVER}")
        self.codex.chmod(0o755)
        self.login = self.work / "operator" / "auth.json"
        self.login.parent.mkdir()
        self.login.write_text("{}")

    def script(self, *steps):
        (self.work / "steps.json").write_text(json.dumps(steps))

    def log(self, kind):
        entries = [json.loads(line) for line in (self.work / "codex.jsonl").read_text().splitlines()]
        return [entry["value"] for entry in entries if entry["kind"] == kind]


class PolicyTests(CodexTestCase):
    def runner(self, **values):
        """The evaluation's own runner, with settings that point to the scripted Codex."""
        runner = PolicyRunner("Codex_Harness", "test-model")
        runner.config.update({"codex_bin": str(self.codex), "auth_file": str(self.login),
                              "record_dir": str(self.records), **values})
        self.addCleanup(runner.close)
        return runner

    def play(self, runner, env=None):
        """Run one episode the way the runner does and return its report."""
        env = env or RecordingRobot()
        self.addCleanup(env.close)
        env.create_session(tasks="align_blocks", max_steps=4, auto_reset=False, terminate_on_success=False)
        env.reset(seeds=[0])
        before = set(self.records.glob("*"))
        with link_session(env=env) as link, redirect_stdout(io.StringIO()):
            try:
                counts = runner.run(link, seeds=[7])
            finally:
                (self.folder,) = set(self.records.glob("*")) - before
        self.assertEqual(counts, [4])  # the examiner rejects a trial with steps left
        return json.loads((self.folder / "report.json").read_text())

    def test_codex_plays_the_episode_and_the_record_shows_it(self):
        self.script(
            {"tool": "get_doc"},
            {"tool": "take_action",
             "says": [{"type": "agentMessage", "text": "I close the gripper."}],
             "arguments": {"waypoints": [{"action": {"left_ee": {"joint_state": [0.0]}}, "steps": 3}],
                           "get_obs": {}}},
            FINISH,
        )
        report = self.play(self.runner(narrate=True))
        self.assertEqual((report["round"], report["task_name"], report["bench_name"], report["seed"]),
                         (1, "align_blocks", "MockRobot", 7))
        self.assertEqual((report["stop_reason"], report["model"], report["codex"]),
                         ("episode_ended", "test-model", "test/0.0.0"))
        self.assertEqual(report["finish"], {"status": "done", "summary": "ok"})
        # The steps are those that Codex used. deploy.py ran the last one.
        self.assertEqual(report["steps"], {"used": 3, "limit": 4, "remaining": 1})
        self.assertEqual((report["tool_calls"], report["tokens"]["totalTokens"]), (3, 3030))
        self.assertFalse({"score", "success"} & set(report))

        (thread,), (turn,) = self.log("thread/start"), self.log("turn/start")
        self.assertEqual(turn["input"], [{"type": "text", "text": "Execute align_blocks"}])
        self.assertIn("Before every tool call", thread["baseInstructions"])
        calls = [json.loads(line) for line in (self.folder / "calls.jsonl").read_text().splitlines()]
        self.assertEqual([call["tool"] for call in calls], ["get_doc", "take_action", "finish"])
        self.assertEqual((self.folder / "002_cam_head.jpg").read_bytes()[:2], b"\xff\xd8")
        transcript = (self.folder / "transcript.md").read_text()
        for text in ("## 1. get_doc", "I close the gripper.", "![002_cam_head](002_cam_head.jpg)", "## End"):
            self.assertIn(text, transcript)
        for name in ("codex_messages.jsonl", "codex_setup.json", "codex_stderr.log"):
            self.assertTrue((self.folder / name).is_file(), name)
        self.assertEqual(len(list(self.folder.glob("rollout-*.jsonl"))), 1)

    def test_codex_runs_without_tools_of_its_own(self):
        self.script(FINISH)
        self.play(self.runner())
        (started,) = self.log("started")
        switches = app_server.codex_overrides(POLICY / "codex_config.toml")
        self.assertIn("features.shell_tool=false", switches)
        self.assertLessEqual({*switches, "--strict-config"}, set(started["args"]))
        entry = json.loads((self.folder / "codex_setup.json").read_text())["catalog_entry"]
        for key in ("tool_mode", "multi_agent_version", "apply_patch_tool_type"):
            self.assertIsNone(entry[key], key)

    def test_the_time_inside_tool_calls_is_not_the_agents(self):
        simulated = 0.0

        class Slow(RecordingRobot):
            def _on_take_action_chunk(self, *args, **kwargs):
                nonlocal simulated
                simulated += 10_000.0
                return super()._on_take_action_chunk(*args, **kwargs)

        self.script({"tool": "take_action", "arguments": {"waypoints": [{"action": {}, "steps": 1}]}}, FINISH)
        clock = SimpleNamespace(monotonic=lambda: time.monotonic() + simulated)
        with patch.object(app_server, "time", clock):
            report = self.play(self.runner(), Slow())
        self.assertEqual(report["stop_reason"], "episode_ended")
        self.assertGreaterEqual(report["tool_time_s"], 10_000)
        self.assertLess(report["agent_time_s"], 1000)

    def test_a_call_after_finish_does_not_reach_the_robot(self):
        env = RecordingRobot()
        self.script(FINISH, {"tool": "take_action", "arguments": {"waypoints": [{"action": {}, "steps": 1}]}})
        report = self.play(self.runner(), env)
        self.assertEqual((report["tool_calls"], report["steps"]["used"]), (2, 0))
        self.assertIn("EPISODE_ENDED", self.log("reply")[1]["contentItems"][0]["text"])
        self.assertEqual(len(env.chunks), 1)  # the final hold

    def test_every_episode_starts_a_fresh_codex(self):
        runner = self.runner(codex_bin=os.path.relpath(self.codex))
        self.script(FINISH)
        rounds = [self.play(runner)["round"], self.play(runner)["round"]]
        self.assertEqual(rounds, [1, 2])
        self.assertEqual(len({entry["pid"] for entry in self.log("started")}), 2)
        self.assertEqual(len(list(self.records.iterdir())), 2)

    def test_an_episode_that_codex_leaves_without_finish_is_completed(self):
        self.script({"tool": "get_obs"})
        report = self.play(self.runner())
        self.assertEqual((report["stop_reason"], report["finish"]), ("model_stopped", None))

    def test_a_codex_that_hangs_ends_the_turn_at_the_time_limit(self):
        self.script({"tool": "get_obs", "stall": True})
        # Codex's npm launcher can run it as a child, to which a kill is not passed on.
        launcher = self.work / "launcher"
        launcher.write_text(f"#!/bin/bash\n{shlex.quote(str(self.codex))} \"$@\" <&0 &\n"
                            "trap 'kill $!' TERM\nwait $!\nwait $!\n")
        launcher.chmod(0o755)
        started = time.monotonic()
        report = self.play(self.runner(codex_bin=str(launcher), time_limit_s=6, end_wait_s=1))
        self.assertEqual((report["stop_reason"], report["tool_calls"]), ("time_limit", 1))
        self.assertLess(time.monotonic() - started, 30)
        with self.assertRaises(ProcessLookupError):
            os.kill(self.log("started")[0]["pid"], 0)
        self.assertLess(report["agent_time_s"], 7)  # without the wait for Codex to exit

    def test_failures_are_recorded_and_raised(self):
        crashing = RecordingRobot()
        crashing.crash = True
        cases = [
            ("codex_error", [{"tool": "get_obs"}, {"fail": True}], None, RuntimeError),
            ("tool_error", [{"tool": "take_action", "arguments": {"waypoints": [{"action": {}, "steps": 1}]}}],
             crashing, SandboxError),
        ]
        for reason, steps, env, error in cases:
            with self.subTest(reason=reason):
                self.script(*steps)
                with self.assertRaises(error):
                    self.play(self.runner(), env)
                report = json.loads((self.folder / "report.json").read_text())
                self.assertEqual(report["stop_reason"], reason)
                self.assertIn("error", report)

    def test_codex_gets_a_login_or_an_api_key_and_a_home_of_its_own(self):
        self.script(FINISH)
        api = {"auth": "api_key", "api_base": "https://models.example/v1", "api_key_env": "TEST_API_KEY"}
        with patch.dict(os.environ, {"TEST_API_KEY": "key-for-the-test"}):
            self.play(self.runner())
            self.play(self.runner(**api))
        login, key = self.log("started")
        self.assertTrue(login["login"])
        self.assertFalse(key["login"])
        self.assertEqual(key["env"]["TEST_API_KEY"], "key-for-the-test")
        self.assertIn('model_providers.api.base_url="https://models.example/v1"', key["args"])
        for entry in (login, key):
            self.assertNotIn(os.environ["HOME"], (entry["env"]["HOME"], entry["env"]["CODEX_HOME"]))
        for path in self.records.rglob("*"):
            if path.is_file():
                self.assertNotIn(b"key-for-the-test", path.read_bytes(), path)

    def test_settings_that_cannot_work_stop_before_any_step(self):
        cases = [
            ({"auth_file": "missing/auth.json"}, "No Codex login at missing/auth.json"),
            ({"auth": "api_key"}, "needs an http"),
            ({"auth": "api_key", "api_base": "https://models.example/v1", "api_key_env": "UNSET_TEST_KEY"},
             "UNSET_TEST_KEY holds no API key"),
            ({"auth": "token"}, "auth must be subscription or api_key"),
            ({"codex_bin": "no-such-codex"}, "No Codex executable"),
            ({"jpeg_quality": 0}, "jpeg_quality"),
            ({"effrot": "low"}, "Unknown policy settings"),
        ]
        for values, message in cases:
            with self.subTest(message=message):
                self.records.mkdir(exist_ok=True)
                env = RecordingRobot()
                self.addCleanup(env.close)
                env.create_session(tasks="align_blocks", auto_reset=False, terminate_on_success=False)
                env.reset(seeds=[0])
                with link_session(env=env) as link, self.assertRaisesRegex(ValueError, message):
                    self.runner(**values).run(link)
                self.assertEqual((env.steps, list(self.records.iterdir())), (0, []))

    def test_deploy_yml_has_every_setting_and_the_defaults_resolve(self):
        config = yaml.safe_load((POLICY / "deploy.yml").read_text())
        self.assertEqual(set(config), set(DEPLOYMENT_KEYS))
        with patch.dict(os.environ, {"CODEX_HOME": "/logins/codex", "EVAL_RESULT_DIR": "/results"}):
            chosen = settings()
        self.assertEqual(chosen.auth_file, Path("/logins/codex/auth.json"))
        self.assertEqual(chosen.record_dir, Path("/results/Codex_Harness"))
        self.assertIn("features.shell_tool=false", app_server.codex_overrides(chosen.codex_config))
        with self.assertRaisesRegex(ValueError, "deploy.yml has no effort"):
            Settings.from_deployment({key: config[key] for key in config if key != "effort"})


class LaunchTests(CodexTestCase):
    """``eval.sh`` with the examiner's mock robot and the scripted Codex."""

    def launch(self, **environment):
        config = yaml.safe_load((POLICY / "deploy.yml").read_text())
        self.assertEqual(config["codex_bin"], "codex")
        self.codex.rename(self.work / "codex")
        return subprocess.Popen(
            ["bash", POLICY / "eval.sh", "RoboDojo", "stack_bowls", "test-model", "arx_x5", "0", "0", "0",
             "current", "current"],
            cwd=self.work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            env={**os.environ, "EVAL_ENV_TYPE": "debug", "EVAL_TIMEOUT_S": "60",
                 "PATH": os.pathsep.join((str(self.work), str(Path(sys.executable).parent), os.environ["PATH"])),
                 "CODEX_HOME": str(self.login.parent), "EVAL_RESULT_DIR": str(self.records),
                 "TMPDIR": str(self.work), **environment},
        )

    def test_eval_sh_scores_two_rounds(self):
        self.script({"tool": "take_action", "arguments": {"waypoints": [{"action": {}, "steps": 2}]}}, FINISH)
        process = self.launch(EVAL_EPISODES="2", DEBUG_OBS_ENCODED="1")
        output, _ = process.communicate(timeout=60)
        self.assertEqual(process.returncode, 0, output)
        self.assertIn("2 rounds, 2 trials, mean score=1.000000", output)
        self.assertIn("[MAIN] eval finished", output)
        self.assertEqual(output.count("[codex] stop=episode_ended steps=2/4"), 2)
        self.assertEqual(len(list((self.records / "Codex_Harness").iterdir())), 2)

    def test_a_timeout_leaves_no_codex_behind(self):
        self.script({"tool": "get_obs", "stall": True})
        process = self.launch(EVAL_TIMEOUT_S="15")
        output, _ = process.communicate(timeout=60)
        self.assertNotEqual(process.returncode, 0)
        self.assertIn("Policy exceeded 15s", output)
        (started,) = self.log("started")
        with self.assertRaises(ProcessLookupError):
            os.kill(started["pid"], 0)
        # Its private home is gone, and its rollout is in the record.
        self.assertEqual(list(self.work.glob("codex-harness-*")), [])
        self.assertEqual(len(list((self.records / "Codex_Harness").glob("*/rollout-*.jsonl"))), 1)


if __name__ == "__main__":
    unittest.main()
