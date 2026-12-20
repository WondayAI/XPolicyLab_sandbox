"""Exercise layout limits and PhysX recovery with a real grant and policy worker."""

import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SDK = Path(__file__).resolve().parents[1] / "third_party/robosandbox_api"
if not (SDK / "demos/provider/mock_robot.py").is_file():
    raise unittest.SkipTest("Initialize the RoboSandbox submodule")
if str(SDK) not in sys.path:
    sys.path.insert(0, str(SDK))

from demos.provider.mock_robot import DemoSourceRobotEnv
from robosandbox_api import ErrorCode, SandboxError
from XPolicyLab.evaluation import examiner, recovery
from XPolicyLab.evaluation.trials import Trials, configure_dojo


class BrokenScene(DemoSourceRobotEnv):
    def __init__(self, directory):
        super().__init__()
        self.directory = directory
        self.broken = None

    def evaluation_limits(self, task, robot, seed):
        return 25, 6

    def num_envs_limit(self, task, robot):
        return 2

    def _build_task_spec(self, task_name, env_cfg_type=None):
        spec = super()._build_task_spec("align_blocks", env_cfg_type)
        return {**spec, "bench_name": "RoboDojo", "task_name": task_name}

    def _on_reset(self, session_id, params):
        self.ids = params["layout_ids"]
        with (self.directory / "layouts").open("a") as stream:
            print(json.dumps(self.ids), file=stream)
        result = super()._on_reset(session_id, params)
        self.invalid = [i for i, layout in enumerate(self.ids) if layout is None]
        self._dones = [i in self.invalid for i in range(2)]
        return {**result, "dones": self._dones}

    def _on_take_action(self, session_id, actions, **kwargs):
        if self.ids == [0, 1]:
            self.broken = {"physx_broken_envs": [1]}
            raise SandboxError(ErrorCode.SIMULATOR_CRASHED, "broken slot", details=self.broken)
        marker = self.directory / "fatal"
        if self.ids == [3, 4] and not marker.exists():
            marker.touch()
            self.broken = {"physx_fatal": True}
            raise SandboxError(ErrorCode.SIMULATOR_CRASHED, "fatal", details=self.broken)
        return super()._on_take_action(session_id, actions, **kwargs)

    def consume_physx_error(self):
        error, self.broken = self.broken, None
        return error

    def _on_finish(self, session_id, **kwargs):
        result = super()._on_finish(session_id, **kwargs)
        result["summary"]["invalid_env_ids"] = self.invalid
        return result

    def _on_close_session(self, session_id):
        if self.ids == [3, 4] and not (self.directory / "close_failed").exists():
            (self.directory / "close_failed").touch()
            raise SandboxError(ErrorCode.INTERNAL, "dead GPU context during cleanup")
        return super()._on_close_session(session_id)


def run_attempt(directory):
    argv = [
        "examiner", "--mode", "sim", "--benchmark", "RoboDojo", "--task", "align_blocks_random",
        "--robot", "arx_x5", "--num-envs", "2", "--max-steps", "2", "--seed", "0",
        "--recovery-dir", str(directory), "--output", str(directory), "--timeout-s", "12",
        "--command", sys.executable, "-B", "-m", "XPolicyLab.evaluation.runner", "--policy", "demo_policy",
    ]
    with patch.object(sys, "argv", argv), patch.object(examiner, "make_environment", return_value=BrokenScene(directory)):
        try:
            examiner.main()
        except recovery.RestartSimulator:
            raise SystemExit(99)


class DojoRecoveryTests(unittest.TestCase):
    def test_broken_then_fatal_then_short_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            command = [sys.executable, "-B", str(Path(__file__).resolve()), "--attempt", tmp]
            recovery.supervise(command, attempts=2, directory=directory)
            batches = [json.loads(row) for row in (directory / "layouts").read_text().splitlines()]
            self.assertEqual(batches, [[0, 1], [0, 2], [3, 4], [3, 4], [5, None]])
            report = json.loads((directory / "_result.json").read_text())
            self.assertEqual(report["eval_time"], 5)
            self.assertEqual(report["target"], 25)
            self.assertFalse(report["target_reached"])
            self.assertEqual(report["skipped_layout_ids"], [1])
            self.assertEqual([d["layout_id"] for d in report["details"].values()], [0, 2, 3, 4, 5])
            self.assertEqual(report["success_rate"], 1.0)
            self.assertEqual(report["score"], 100.0)
            self.assertTrue((directory / "close_failed").is_file())
            self.assertFalse((directory / "policy.pid").exists())

    def test_mixed_fault_keeps_slots_and_skips_already_unstable(self):
        trials = Trials(5, 6)
        trials.broken(trials.layouts(3), bad_ids=[1], unstable=[0])
        with tempfile.TemporaryDirectory() as tmp:
            trials.save(Path(tmp))
            resumed = Trials.resume(5, 6, Path(tmp))
        self.assertEqual(resumed.layouts(3), [None, 3, 2])
        self.assertEqual(resumed.skipped, [0, 1])
        self.assertEqual(resumed.next_layout, 4)
        raw = {"dones": [True] * 3, "scores": [0, .2, 1], "step_counts": [0, 3, 3],
               "goal_success": [False, False, True], "summary": {"invalid_env_ids": [0]}}
        ids = [None, 3, 2]
        scores = examiner._validated_scores(raw, [3] * 3, dojo=True, ids=ids)
        resumed.record(raw, ids, scores, dojo=True)
        self.assertEqual([d["layout_id"] for d in resumed.details], [3, 2])
        self.assertEqual(resumed.layouts(3), [4, 5])

    def test_budget_independent_of_clutter_cap(self):
        with tempfile.TemporaryDirectory() as tmp, BrokenScene(Path(tmp)) as provider:
            for episodes, total, expected in ((None, None, 25), (2, None, 12), (None, 3, 3), (None, 50, 25)):
                args = SimpleNamespace(num_envs=6, task="align_blocks_random", robot="arx_x5",
                                       seed=7, episodes=episodes, eval_num=total)
                configure_dojo(provider, args)
                self.assertEqual((args.num_envs, args.target, args.available), (2, expected, 6))

    def test_exact_native_budget_at_two_slots(self):
        trials = Trials(25, 50)
        batches = []
        while trials.remaining:
            ids = trials.layouts(2)
            batches.append(ids)
            trials.record({"goal_success": [False, True]}, ids, [0.4, 1.0][:len(ids)], dojo=True)
        self.assertEqual(len(batches), 13)
        self.assertEqual(batches[-1], [24])
        self.assertEqual(trials.report()["success_rate"], 12 / 25)
        self.assertAlmostEqual(trials.report()["score"], (12 + 13 * 0.4) * 4)

    def test_no_retry_for_normal_exit_and_cap_fatal_restarts(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for code, count in ((3, 1), (99, 2)):
                marker = folder / str(code)
                command = [sys.executable, "-c", "import sys; open(sys.argv[1],'a').write('x'); "
                           "sys.exit(int(sys.argv[2]))", str(marker), str(code)]
                with self.assertRaises(SystemExit) as exc:
                    recovery.supervise(command, attempts=2, directory=folder)
                self.assertEqual(exc.exception.code, code)
                self.assertEqual(marker.read_text(), "x" * count)

    def test_watchdog_exit_reaps_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            script = """
from pathlib import Path
import os, subprocess, sys
folder = Path(sys.argv[1])
proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"], start_new_session=True)
sim = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"])
(folder / "policy.pid").write_text(str(proc.pid))
(folder / "observed").write_text(str(proc.pid) + " " + str(sim.pid))
os._exit(99)
"""
            with self.assertRaises(SystemExit):
                recovery.supervise([sys.executable, "-c", script, tmp], attempts=1, directory=directory)
            for pid in (directory / "observed").read_text().split():
                with self.assertRaises(ProcessLookupError):
                    os.kill(int(pid), 0)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--attempt"]:
        run_attempt(Path(sys.argv[2]))
    else:
        unittest.main()
