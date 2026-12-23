"""Check the native evaluation rules that extend the SDK's RoboDojo adapter, without Isaac."""

from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

try:
    from robosandbox_api import ErrorCode, SandboxError
except ImportError as exc:
    raise unittest.SkipTest("Install the RoboSandbox SDK") from exc

from XPolicyLab.evaluation.simulators import robodojo


class Monitor:
    """Stand in for RoboDojo's ``physx_warning_monitor``."""

    def __init__(self):
        self.calls, self.broken, self.fatal = [], set(), False

    def start(self, enabled):
        self.calls.append("start")

    def reset(self):
        self.calls.append("reset")

    def restore_stdio(self):
        self.calls.append("restore")

    def shutdown(self):
        self.calls.append("shutdown")

    def get_broken_envs(self):
        return self.broken

    def is_fatal(self):
        return self.fatal


class Adapter:
    """Keep only what the subclass uses of the SDK's ``RoboDojoEnv``."""

    max_slots = 8
    tasks = ["push", "push_random"]

    def __init__(self, root, articulation=True):
        self.root, self.assets, self.cfg = root, root / "Assets", root / "env_cfg"
        self.fault = None
        self.calls = []
        self.task_env = {"Articulation": ["drawer"]} if articulation else {}
        self.env = SimpleNamespace(current_env_seed_map={}, unstable_envs={2},
                                   close=lambda: self.calls.append("stage closed"))

    def _bundle(self):
        return SimpleNamespace(task_env=self.task_env, eval_cfg=SimpleNamespace())

    def _on_reset(self, session_id, params):
        self.env.current_env_seed_map = {0: 10, 1: 11, 2: 12}
        self.calls.append("reset")

    def _step(self, actions, active):
        if self.fault:
            raise self.fault
        return {"step_counts": [1]}

    def _close_env(self):
        self.calls.append("env closed")

    def _on_close(self):
        self.calls.append("app closed")


class RoboDojoRulesTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.monitor = Monitor()
        module = ModuleType("src.eval_client.physx_warning_monitor")
        module.get_monitor = lambda: self.monitor
        names = {"src": ModuleType("src"), "src.eval_client": ModuleType("src.eval_client"), module.__name__: module}
        patcher = patch.dict(sys.modules, names)
        patcher.start()
        self.addCleanup(patcher.stop)

    def start(self, **kwargs):
        env = robodojo(Adapter)(self.root, **kwargs)
        env.bundle = env._bundle()
        env._on_reset("session", {})
        return env

    def crash(self, env):
        env.fault = RuntimeError("tensor view is invalid")
        with self.assertRaises(SandboxError) as caught:
            env._step([], [0])
        self.assertEqual(caught.exception.code, ErrorCode.SIMULATOR_CRASHED)
        return env.consume_physx_error()

    def write(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def test_trial_budget_comes_from_the_benchmark(self):
        self.write("task/RoboDojo/config/_task.yml", "common: {eval_nums: 50}\ntasks: {push: {eval_nums: 25}}\n")
        for name in ("push_0", "push_1", "push_random_0", "pushed_0", "push_x"):
            self.write(f"Assets/Eval_Layout/RoboDojo/arx_x5/3/{name}.json", "{}")
        env = robodojo(Adapter)(self.root)
        self.assertEqual(env.evaluation_limits("push", "arx_x5", 3), (25, 2))
        self.assertEqual(env.evaluation_limits("push_random", "arx_x5", 3), (50, 1))
        with self.assertRaises(SandboxError) as caught:
            env.evaluation_limits("fold", "arx_x5", 3)
        self.assertEqual(caught.exception.code, ErrorCode.TASK_NOT_FOUND)

    def test_only_cluttered_scenes_reduce_the_slot_limit(self):
        self.write("env_cfg/arx_x5.yml", "config: {sim: small}\n")
        self.write("env_cfg/sim/small.yml", "scene: {clutter_env_limit: 3}\n")
        env = robodojo(Adapter)(self.root)
        self.assertEqual(env.num_envs_limit("push", "arx_x5"), 8)
        self.assertEqual(env.num_envs_limit("push_random", "arx_x5"), 3)

    def test_each_batch_gets_a_new_stage_and_a_clean_monitor(self):
        env = self.start()
        self.assertTrue(env.bundle.eval_cfg.physx_monitor_enabled)
        env._on_reset("session", {})
        self.assertEqual(env.calls, ["reset", "stage closed", "reset"])
        self.assertEqual(self.monitor.calls, ["start", "reset", "reset"])
        env._on_close()
        self.assertEqual(env.calls[-1], "app closed")
        self.assertEqual(self.monitor.calls[-2:], ["restore", "shutdown"])

    def test_broken_slots_are_reported_once(self):
        env = self.start()
        self.monitor.broken = {1, 7}
        self.assertEqual(self.crash(env), {"physx_broken_envs": [1], "unstable_envs": [2]})
        self.assertIsNone(env.consume_physx_error())
        env._close_env()
        self.assertEqual(env.calls[-1], "env closed")

    def test_dead_simulator_is_not_closed(self):
        env = self.start()
        self.monitor.fatal = True
        self.assertEqual(self.crash(env), {"physx_fatal": True})
        env._close_env()
        env._on_close()
        self.assertEqual(env.calls, ["reset"])
        self.assertEqual(self.monitor.calls[-2:], ["restore", "shutdown"])

    def test_other_failures_stay_failures(self):
        for articulation in (True, False):
            with self.subTest(articulation=articulation):
                env = self.start(articulation=articulation)
                env.fault = RuntimeError("bug in a policy action")
                with self.assertRaisesRegex(RuntimeError, "bug in a policy action"):
                    env._step([], [0])
                self.assertIsNone(env.consume_physx_error())
        self.assertEqual(self.monitor.calls.count("start"), 1)


if __name__ == "__main__":
    unittest.main()
