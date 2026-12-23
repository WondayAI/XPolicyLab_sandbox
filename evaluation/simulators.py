"""Native evaluation rules on top of the SDK's simulator adapters.

The adapters run episodes and score them. Trial budgets and the treatment of
simulator faults belong to the examiner and follow each benchmark's own evaluator.
"""

from __future__ import annotations

from contextlib import contextmanager
import re

import yaml

from robosandbox_api import ErrorCode, SandboxError


def _read_yaml(path):
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def robodojo(base):
    """Extend the SDK's ``RoboDojoEnv`` with the rules of RoboDojo's ``src/eval_client/main.py``."""

    class RoboDojo(base):
        _monitor = None
        _physx_error = None

        def evaluation_limits(self, task, robot, seed):
            """Return the native number of trials and the number of saved layouts, without launching Isaac."""
            if task not in self.tasks:
                raise SandboxError(ErrorCode.TASK_NOT_FOUND, f"unknown RoboDojo task: {task!r}")
            config = _read_yaml(self.root / "task/RoboDojo/config/_task.yml")
            default = config.get("common", {}).get("eval_nums", 50)
            budget = int(config["tasks"].get(task, {}).get("eval_nums", default))
            layouts = self.assets / "Eval_Layout/RoboDojo" / robot / str(int(seed))
            pattern = re.compile(rf"{re.escape(task)}_\d+\.json")
            return budget, sum(1 for path in layouts.iterdir() if pattern.fullmatch(path.name))

        def num_envs_limit(self, task, robot):
            """Return the slot limit that the adapter applies to a cluttered scene."""
            if not task.endswith("_random"):
                return self.max_slots
            sim = _read_yaml(self.cfg / f"{robot}.yml")["config"]["sim"]
            scene = _read_yaml(self.cfg / "sim" / f"{sim}.yml").get("scene", {})
            return min(self.max_slots, int(scene.get("clutter_env_limit", 5)))

        def consume_physx_error(self):
            """Return a confirmed PhysX fault once. The policy's link never shows it."""
            error, self._physx_error = self._physx_error, None
            return error

        def _bundle(self, *args):
            bundle = super()._bundle(*args)
            if bundle.task_env.get("Articulation"):
                from src.eval_client.physx_warning_monitor import get_monitor

                # The adapter launches Kit next, which has to inherit the redirected output.
                self._monitor = get_monitor()
                self._monitor.start(enabled=True)
                bundle.eval_cfg.physx_monitor_enabled = True
            return bundle

        @contextmanager
        def _physx_faults(self):
            """Attribute any failure to PhysX if the native monitor confirms it."""
            try:
                yield
            except Exception as exc:
                if self._monitor is None:
                    raise
                if self._monitor.is_fatal():
                    details = {"physx_fatal": True}
                else:
                    broken = self._monitor.get_broken_envs() & self.env.current_env_seed_map.keys()
                    if not broken:
                        raise
                    details = {"physx_broken_envs": sorted(broken), "unstable_envs": sorted(self.env.unstable_envs)}
                self._physx_error = details
                raise SandboxError(ErrorCode.SIMULATOR_CRASHED, f"RoboDojo PhysX fault: {exc}",
                                   details=details) from exc

        def _on_reset(self, session_id, params):
            self._physx_error = None
            if self._monitor is not None:
                self._monitor.reset()
            if self.env.current_env_seed_map:
                # The native evaluator rebuilds the stage for every batch.
                self.env.close()
            with self._physx_faults():
                return super()._on_reset(session_id, params)

        def _on_get_obs(self, *args, **kwargs):
            with self._physx_faults():
                return super()._on_get_obs(*args, **kwargs)

        def _step(self, *args):
            with self._physx_faults():
                return super()._step(*args)

        def _on_finish(self, *args, **kwargs):
            with self._physx_faults():
                return super()._on_finish(*args, **kwargs)

        def _close_env(self):
            # Closing the stage of a dead CUDA context can hang. A new process replaces this one.
            if self._monitor is None or not self._monitor.is_fatal():
                super()._close_env()

        def _on_close(self):
            if self._monitor is None:
                return super()._on_close()
            try:
                if not self._monitor.is_fatal():
                    super()._on_close()
            finally:
                self._monitor.restore_stdio()
                self._monitor.shutdown()

    return RoboDojo


def robotwin(base):
    """Extend the SDK's ``RoboTwinEnv`` to keep the native verdict of a rollout that the simulator ended."""

    class RoboTwin(base):
        _ended_rollout = None

        def consume_ended_rollout(self):
            """Return the completed steps and the success of such a rollout once."""
            rollout, self._ended_rollout = self._ended_rollout, None
            return rollout

        def _on_reset(self, session_id, params):
            self._ended_rollout = None
            return super()._on_reset(session_id, params)

        def _execute_action(self, *args):
            try:
                return super()._execute_action(*args)
            except SandboxError as exc:
                if exc.code == ErrorCode.SIMULATOR_CRASHED and "completed_steps" in exc.details:
                    self._ended_rollout = exc.details["completed_steps"], self._success
                raise

    return RoboTwin
