"""Cross-package evaluation checks using the public SDK and a real policy worker."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SDK = Path(__file__).resolve().parents[1] / "third_party/robosandbox_api"
if not (SDK / "src/robosandbox_api/__init__.py").is_file():
    raise unittest.SkipTest("Initialize the RoboSandbox submodule for sandbox integration tests")
if str(SDK) not in sys.path:
    sys.path.insert(0, str(SDK))

from demos.provider.mock_robot import DemoSourceRobotEnv
from demos.provider.reach_target import ReachTargetEnv
from robosandbox_api import ErrorCode, SandboxError, hold_action
from robosandbox_api.access import link_session
from XPolicyLab.evaluation import EnvManager, examiner
from XPolicyLab.evaluation.runner import PolicyRunner


class EvaluationContractTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name)

    def launch(self, env, *, task="align_blocks", robot="arx_x5", slots=2):
        argv = ["examiner", "--mode", "debug", "--benchmark", "MockRobot", "--task", task,
                "--robot", robot, "--seed", "7", "--num-envs", str(slots), "--max-steps", "2",
                "--episodes", "2", "--timeout-s", "15", "--output", str(self.output),
                "--command", sys.executable, "-B", "-m", "XPolicyLab.evaluation.runner",
                "--policy", "demo_policy", "--checkpoint", "test-model"]
        with patch.object(sys, "argv", argv), patch.object(examiner, "make_environment", return_value=env):
            examiner.main()
        return json.loads((self.output / "_result.json").read_text())

    def test_stale_observation_stops_before_next_action(self):
        class Stale(DemoSourceRobotEnv):
            def _on_get_obs(self, *args, **kwargs):
                result = super()._on_get_obs(*args, **kwargs)
                result["step_counts"] = [0]
                return result

        env = Stale()
        with self.assertRaises(RuntimeError):
            self.launch(env, slots=1)
        self.assertEqual(env._step_counts, [1])
        self.assertFalse(list(self.output.iterdir()))

    def test_active_slot_at_reset_limit_cannot_keep_moving(self):
        class Late(DemoSourceRobotEnv):
            def _on_reset(self, session_id, params):
                self._max_steps = 5
                return dict(super()._on_reset(session_id, params), max_steps_per_env=[3])

        env = Late()
        with self.assertRaises(RuntimeError):
            self.launch(env, slots=1)
        self.assertEqual(env._step_counts, [3])
        self.assertFalse(list(self.output.iterdir()))

    def test_candidate_and_recorded_checkpoint_must_match_before_motion(self):
        env = DemoSourceRobotEnv()
        with patch.object(examiner, "_model_identity", return_value=("demo_policy", "other")), \
             self.assertRaises(RuntimeError):
            self.launch(env, slots=1)
        self.assertEqual(env._step_counts, [0])
        self.assertFalse(list(self.output.iterdir()))

    def test_completed_output_directory_cannot_be_reused(self):
        path = self.output / "_result.json"
        path.write_text('{"seed": 1}')
        with self.assertRaises(FileExistsError):
            self.launch(DemoSourceRobotEnv(), slots=1)
        self.assertEqual(json.loads(path.read_text()), {"seed": 1})

    def test_mismatched_task_or_benchmark_in_any_slot_stops_before_reset(self):
        class WrongIdentity(DemoSourceRobotEnv):
            def _on_create_session(self, params):
                session = super()._on_create_session(params)
                session["task_specs"][1][field] = value
                return session

        for field, value in (("task_name", "cover_blocks"), ("bench_name", "Elsewhere")):
            env = WrongIdentity()
            with self.subTest(field=field), patch.object(env, "_on_reset", wraps=env._on_reset) as reset, \
                 patch.object(env, "_on_close_session", wraps=env._on_close_session) as close, \
                 patch.object(examiner, "policy_worker") as worker:
                with self.assertRaisesRegex(ValueError, value):
                    self.launch(env)
                reset.assert_not_called()
                worker.assert_not_called()
                close.assert_called_once()
                self.assertFalse(list(self.output.iterdir()))

    def test_finish_cannot_inflate_the_observed_control_count(self):
        class Early(DemoSourceRobotEnv):
            def _on_take_action(self, session_id, actions, *, batch_id=None, env_ids=None):
                result = super()._on_take_action(session_id, actions, batch_id=batch_id, env_ids=env_ids)
                self._dones = result["dones"] = [True]
                return result

            def _on_finish(self, *args, **kwargs):
                return dict(super()._on_finish(*args, **kwargs), step_counts=[2])

            def _on_get_obs(self, *args, **kwargs):
                result = super()._on_get_obs(*args, **kwargs)
                if inflate_live and self._dones[0]:
                    result["step_counts"] = [2]
                return result

        for inflate_live in (False, True):
            with self.subTest(inflate_live=inflate_live), self.assertRaisesRegex(RuntimeError, "Invalid evaluation"):
                self.launch(Early(), slots=1)
            self.assertFalse(list(self.output.iterdir()))

    def test_provider_cannot_change_requested_trial_budget(self):
        class Resized(DemoSourceRobotEnv):
            def _on_create_session(self, params):
                return super()._on_create_session(dict(params, num_envs=actual))

        for requested, actual in ((3, 1), (1, 3)):
            with self.subTest(requested=requested), self.assertRaisesRegex(ValueError, "slots"):
                self.launch(Resized(), slots=requested)
            self.assertFalse(list(self.output.iterdir()))

    def test_missing_provider_seeds_still_counts_each_slot_and_round(self):
        class Unseeded(DemoSourceRobotEnv):
            def _on_reset(self, session_id, params):
                result = super()._on_reset(session_id, params)
                result.pop("seeds")
                return result

        report = self.launch(Unseeded())
        self.assertEqual((report["rounds"], report["eval_time"]), (2, 4))
        self.assertEqual([trial["seed"] for trial in report["details"].values()], [None] * 4)
        self.assertEqual(report["mean_score"], 1.0)

    def test_reported_simulator_crash_invalidates_entire_batch(self):
        class Crash(DemoSourceRobotEnv):
            def _on_finish(self, *args, **kwargs):
                result = super()._on_finish(*args, **kwargs)
                result.update(scores=[1.0, 0.0], goal_success=[True, False],
                              reward_breakdown=[{"terminal_reason": "success"}, {"terminal_reason": "sim_crash"}])
                return result

        with self.assertRaises(SandboxError) as error:
            self.launch(Crash())
        self.assertEqual(error.exception.code, ErrorCode.SIMULATOR_CRASHED)
        self.assertFalse(list(self.output.iterdir()))

    def test_closed_log_pipe_cannot_turn_a_published_score_into_exit_120(self):
        command = [sys.executable, "-B", "-m", "XPolicyLab.evaluation.examiner",
                   "--mode", "debug", "--benchmark", "MockRobot", "--task", "align_blocks",
                   "--robot", "arx_x5", "--seed", "7", "--num-envs", "1", "--max-steps", "1",
                   "--timeout-s", "10", "--output", str(self.output),
                   "--command", sys.executable, "-B", "-m", "XPolicyLab.evaluation.runner",
                   "--pol", "demo_policy", "--check", "live-ckpt"]
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(
            (str(SDK.parents[2]), str(SDK / "src"), os.getenv("PYTHONPATH", ""))))
        with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as proc:
            for line in proc.stdout:
                if "[ENV] Scores:" in line:
                    proc.stdout.close()
                    break
            else:
                self.fail(proc.stderr.read())
            code = proc.wait(timeout=15)
            self.assertEqual(code, 0, proc.stderr.read())
        report = json.loads((self.output / "_result.json").read_text())
        self.assertEqual((report["policy_name"], report["ckpt_name"]), ("demo_policy", "live-ckpt"))

    def test_reference_provider_without_optional_labels(self):
        runner = PolicyRunner("demo_policy")
        self.addCleanup(runner.close)
        with ReachTargetEnv() as env:
            env.create_session(tasks="reach_target", num_envs=1)
            env.reset()
            with link_session(env=env) as link:
                self.assertEqual(runner.run(link), [5])
                self.assertIsNone(runner.policy.model_cfg["bench_name"])
                self.assertIsNone(runner.policy.model_cfg["env_cfg_type"])
        report = self.launch(ReachTargetEnv(), task="reach_target", robot="slider", slots=1)
        self.assertIsNone(report["env_cfg_type"])
        self.assertEqual((report["eval_time"], report["mean_score"]), (2, 0.0))

    def test_inactive_unlabelled_slot_has_no_vote_in_mean(self):
        class Inactive(DemoSourceRobotEnv):
            def _on_create_session(self, params):
                result = super()._on_create_session(params)
                for key in ("bench_name", "env_cfg_type"):
                    result["task_specs"][0].pop(key)
                return result

            def _on_reset(self, session_id, params):
                result = super()._on_reset(session_id, params)
                self._dones[0] = True
                result["observations"][0]["vision"] = {}
                result["dones"] = self._dones[:]
                return result

            def _on_take_action(self, session_id, actions, *, batch_id=None, env_ids=None):
                if len(actions) != 1 or env_ids != [1]:
                    raise AssertionError("Expected an action for the active slot only")
                return super()._on_take_action(session_id, actions, batch_id=batch_id, env_ids=env_ids)

        report = self.launch(Inactive())
        self.assertEqual((report["env_cfg_type"], report["mean_score"]), ("arx_x5", 1.0))
        self.assertEqual((report["rounds"], report["eval_time"]), (2, 2))
        self.assertEqual([d["seed"] for d in report["details"].values()], [8, 10])
        self.assertEqual(report["inactive_slots"], [{"round": 1, "slot": 0}, {"round": 2, "slot": 0}])

    def test_optional_labels_need_only_agree_where_provided(self):
        with DemoSourceRobotEnv() as env:
            env.create_session(tasks="align_blocks", num_envs=2)
            env.reset()
            with link_session(env=env) as link:
                specs = link.task_specs
                specs[0].pop("bench_name")
                specs[1].pop("env_cfg_type")
                partial = SimpleNamespace(num_envs=2, active_env_ids=[0, 1], task_specs=specs,
                                          max_steps_per_env=link.max_steps_per_env)
                manager = EnvManager(partial)
                self.assertEqual((manager.bench_name, manager.env_cfg_type), ("MockRobot", "arx_x5"))
                specs[0]["bench_name"] = "Elsewhere"
                with self.assertRaisesRegex(ValueError, "bench_name"):
                    EnvManager(partial)

    def test_task_specs_state_the_step_limits_of_the_session(self):
        with DemoSourceRobotEnv() as env:
            env.create_session(tasks="align_blocks", num_envs=2, max_steps=7)
            env.reset()
            with link_session(env=env) as link:
                self.assertNotEqual(link.task_specs[0]["max_steps"], 7)
                self.assertEqual([spec["max_steps"] for spec in EnvManager(link).task_specs], [7, 7])

    def test_lost_reply_is_looked_up_without_a_second_action(self):
        with DemoSourceRobotEnv() as provider:
            provider.create_session(tasks="align_blocks", num_envs=1, max_steps=9)
            provider.reset()
            with link_session(env=provider) as link:
                env = EnvManager(link)
                action = hold_action(env.get_obs()["observations"][0], env.action_spec)
                for name, actions, steps in (("take_action", [action], 1), ("take_action_chunk", [[action] * 2], 2)):
                    before, results, send = env.step_counts[0], [], getattr(link, name)

                    def lose_reply(*args, **kwargs):
                        results.append(send(*args, **kwargs))
                        raise SandboxError(ErrorCode.CONNECTION_LOST, "reply lost", write_state="pending",
                                           details={"request_id": "a1"})

                    with self.subTest(call=name), patch.object(link, name, lose_reply), \
                         patch.object(link, "recover_action", side_effect=lambda _: results[0]) as recover:
                        self.assertIs(getattr(env, name)(actions), results[0])
                        recover.assert_called_once_with("a1")
                        self.assertEqual((len(results), env.step_counts[0] - before), (1, steps))

                for code, state, details in (
                    (ErrorCode.CONNECTION_LOST, "pending", {}),
                    (ErrorCode.CONNECTION_LOST, "lost", {"request_id": "a1"}),
                    (ErrorCode.SLOT_BUSY, "pending", {"request_id": "earlier"}),
                ):
                    error = SandboxError(code, "no result", write_state=state, details=details)
                    with self.subTest(code=code, state=state), patch.object(link, "take_action", side_effect=error), \
                         patch.object(link, "recover_action") as recover:
                        with self.assertRaises(SandboxError):
                            env.take_action([action])
                        recover.assert_not_called()

    def test_report_checkpoint_matches_runner_default(self):
        command = [sys.executable, "-m", "XPolicyLab.evaluation.runner", "--policy", "demo_policy",
                   "--checkpoint", " NULL "]
        args = SimpleNamespace(command=command, task="align_blocks", seed=1, robot="arx_x5",
                               num_envs=1, max_steps=2)
        with DemoSourceRobotEnv() as env:
            session = env.create_session(tasks=args.task, num_envs=1)
            self.assertIsNone(examiner._run_metadata(args, session)["ckpt_name"])
            with patch.object(Path, "read_text", return_value="policy_name: demo_policy\nckpt_name: default"):
                self.assertEqual(examiner._run_metadata(args, session)["ckpt_name"], "default")

    def test_inactive_slots_do_not_select_or_invalidate_the_model_schema(self):
        class Partial(DemoSourceRobotEnv):
            def _on_reset(self, session_id, params):
                result = super()._on_reset(session_id, params)
                for slot in inactive:
                    self._dones[slot] = True
                    result["observations"][slot]["vision"] = {}
                result["dones"] = self._dones[:]
                return result

        runner = PolicyRunner("demo_policy")
        self.addCleanup(runner.close)
        with Partial() as env:
            env.create_session(tasks="align_blocks", num_envs=2, max_steps=2)
            for number, inactive in enumerate(([0, 1], [0], [0, 1], [1], [])):
                env.reset()
                with link_session(env=env) as link:
                    counts = runner.run(link, seeds=[10, 11] if number == 1 else None)
                    self.assertEqual(counts, [0 if i in inactive else 2 for i in range(2)])
                    if number == 0:
                        self.assertIsNone(runner.policy)
                    elif len(inactive) == 2:
                        self.assertNotIn("seeds", runner.policy.model_cfg)
                        self.assertNotIn("seed", runner.policy.model_cfg)
                        self.assertFalse(runner.policy.model.obs_buffer)
                    else:
                        self.assertTrue(runner.policy.model_cfg["camera_spec"])
                env.finish()

    def test_active_slot_disagreement_still_fails(self):
        with DemoSourceRobotEnv() as env:
            env.create_session(tasks="align_blocks", num_envs=2)
            env.reset()
            with link_session(env=env) as link:
                specs = link.task_specs
                specs[1]["metadata"]["camera_spec"] = {}
                inconsistent = SimpleNamespace(num_envs=2, active_env_ids=[0, 1], task_specs=specs,
                                               max_steps_per_env=link.max_steps_per_env)
                with self.assertRaisesRegex(ValueError, "camera_spec"):
                    EnvManager(inconsistent)

    def test_report_identifies_model_versions_and_actual_reset_budget(self):
        class Shorter(DemoSourceRobotEnv):
            def _on_reset(self, session_id, params):
                self._max_steps = 1
                result = super()._on_reset(session_id, params)
                result["max_steps_per_env"] = [1, 1]
                return result

        report = self.launch(Shorter())
        self.assertEqual((report["policy_name"], report["ckpt_name"]), ("demo_policy", "test-model"))
        self.assertEqual((report["requested_num_envs"], report["num_envs"]), (2, 2))
        self.assertEqual(report["max_steps_per_env"], [2, 2])
        self.assertTrue(report["xpolicylab_version"])
        self.assertTrue(report["robosandbox_api_version"])
        self.assertEqual([(d["max_steps"], d["step_count"]) for d in report["details"].values()],
                         [(1, 1)] * 4)

    def test_session_or_server_cleanup_failure_never_publishes_a_result(self):
        for hook in ("_on_close_session", "_on_close"):
            env = DemoSourceRobotEnv()
            error = SandboxError(ErrorCode.INVALID_FRAME, "failed cleanup")
            with self.subTest(hook=hook), patch.object(env, hook, side_effect=error):
                with self.assertRaisesRegex(SandboxError, "failed cleanup"):
                    self.launch(env)
                self.assertFalse(list(self.output.iterdir()))

    def test_unsuccessful_session_close_never_publishes_a_result(self):
        env = DemoSourceRobotEnv()
        with patch.object(env, "_on_close_session", return_value={"ok": False}):
            with self.assertRaisesRegex(RuntimeError, "close"):
                self.launch(env)
            self.assertFalse(list(self.output.iterdir()))

    def test_interrupted_publication_removes_staging_and_companion_files(self):
        replace = Path.replace

        def fail_result(path, dest):
            if dest.name == "_result.json":
                raise OSError("publication interrupted")
            return replace(path, dest)

        with patch.object(Path, "replace", fail_result), self.assertRaisesRegex(OSError, "interrupted"):
            examiner.publish_report(self.output, {"eval_instruction": "test", "success_rate": 0.5})
        self.assertFalse(list(self.output.iterdir()))

    def test_grant_payload_remains_compatible_with_legacy_runner(self):
        # A legacy runner parses grant payloads directly into SessionAuth after popping seeds.
        legacy = """
import json, os, socket, sys
from robosandbox_api.access import SessionAuth, link_session
from XPolicyLab.evaluation.runner import PolicyRunner
fd = os.environ.pop("XPL_CONTROL_FD", None)
if fd is None:
    reqs, ch = [json.load(sys.stdin)], None
else:
    ch = socket.socket(fileno=int(fd))
    reqs = map(json.loads, ch.makefile("r", encoding="utf-8"))
runner = PolicyRunner("demo_policy")
for data in reqs:
    seeds = data.pop("seeds", None)
    with link_session(auth=SessionAuth(**data)) as link:
        runner.run(link, seeds=seeds)
    if ch is not None:
        ch.sendall(b"1")
"""
        argv = ["examiner", "--mode", "debug", "--benchmark", "MockRobot", "--task", "align_blocks",
                "--robot", "arx_x5", "--seed", "7", "--num-envs", "1", "--max-steps", "1",
                "--episodes", "2", "--timeout-s", "15", "--output", str(self.output),
                "--command", sys.executable, "-B", "-c", legacy]
        with patch.object(sys, "argv", argv), \
             patch.object(examiner, "_model_identity", return_value=("demo_policy", "ckpt-1")), \
             patch.object(examiner, "make_environment", return_value=DemoSourceRobotEnv()):
            examiner.main()
        report = json.loads((self.output / "_result.json").read_text())
        self.assertEqual((report["rounds"], report["eval_time"]), (2, 2))

    def test_concurrent_examiners_cannot_overwrite_same_output_directory(self):
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(
            (str(SDK.parents[2]), str(SDK / "src"), os.getenv("PYTHONPATH", ""))))

        def cmd(seed):
            return [
                sys.executable, "-B", "-m", "XPolicyLab.evaluation.examiner",
                "--mode", "debug", "--benchmark", "MockRobot", "--task", "align_blocks",
                "--robot", "arx_x5", "--seed", str(seed), "--num-envs", "1", "--max-steps", "2",
                "--episodes", "2", "--timeout-s", "15", "--output", str(self.output),
                "--command", sys.executable, "-B", "-m", "XPolicyLab.evaluation.runner",
                "--policy", "demo_policy",
            ]

        p1 = subprocess.Popen(cmd(11), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        p2 = subprocess.Popen(cmd(22), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        out1, err1 = p1.communicate(timeout=20)
        out2, err2 = p2.communicate(timeout=20)
        codes = sorted((p1.returncode, p2.returncode))
        self.assertEqual(codes[0], 0, (out1, err1, out2, err2))
        self.assertNotEqual(codes[1], 0, "Expected second concurrent examiner to fail on output lock")
        winner_seed = 11 if p1.returncode == 0 else 22
        report = json.loads((self.output / "_result.json").read_text())
        self.assertEqual(report["seed"], winner_seed)
