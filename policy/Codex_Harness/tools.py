"""The five tools Codex uses on one episode, named after the Sandbox API calls.

``take_action`` sends each waypoint as one ``take_action_chunk`` that holds its
targets, so one call runs many control steps and a refused waypoint is known.
All waypoints are completed with the API's ``hold_action`` and checked with its
``check_action`` before the first one is sent. A mistake in the arguments goes
back to the model and nothing moves. An error that the model cannot act on,
such as a simulator crash or an expired grant, is raised.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from XPolicyLab.evaluation import EnvManager
from XPolicyLab.sandbox_api import (
    ErrorCode,
    SandboxError,
    check_action,
    data_format,
    hold_action,
    part_kind,
)
from XPolicyLab.utils.process_data import encode_image_bit

from .settings import Settings

INSTRUCTIONS = (
    "You control a robot in a simulator through your tools. Call get_doc first. "
    "Plan safe trajectories yourself: split "
    "long or delicate moves into intermediate take_action waypoints that keep clear of objects, "
    "and check `arrival` in each result before you assume that a motion landed. Give take_action "
    "only what changes: it holds every part you leave out, and a gripper keeps the last target you "
    "gave it, also in later calls. Call finish when the task is done or cannot be done."
)

NARRATE = (
    " Before every tool call, write one or two short sentences: what you see in the latest images "
    "and state, and what you will do next and why."
)
"""Added to ``INSTRUCTIONS`` with the setting ``narrate``."""

Action = dict[str, dict[str, Any]]


class BadArguments(ValueError):
    """The model's arguments cannot be used."""


def tool_specs(cameras: Sequence[str], settings: Settings) -> list[dict[str, Any]]:
    """Dynamic tool definitions with the limits of ``settings``."""
    empty = {"type": "object", "properties": {}, "additionalProperties": False}
    observe = {
        "type": "object",
        "properties": {
            "cameras": {"type": "array", "items": {"type": "string", "enum": list(cameras)}}
        },
        "additionalProperties": False,
    }
    waypoint = {
        "type": "object",
        "properties": {
            "action": {
                "type": "object",
                "description": "{part: {field: [numbers]}} with fields of get_doc's Action section",
            },
            "steps": {"type": "integer", "minimum": 1, "maximum": settings.max_steps_per_call},
        },
        "required": ["action", "steps"],
        "additionalProperties": False,
    }
    return [
        {
            "name": "get_doc",
            "description": (
                "Return the environment document: the task, the control rate and step budget, "
                "every state, camera and action field with its shape, unit and frame, and the "
                "robot's parts and control mapping. Call this first."
            ),
            "inputSchema": empty,
        },
        {
            "name": "get_robot_description",
            "description": (
                "Return the robot description: name, base link, parts with their joints and "
                "links, camera mount links, and the joint or link each state and action "
                "component belongs to."
            ),
            "inputSchema": empty,
        },
        {
            "name": "get_obs",
            "description": (
                "Return RGB images from the chosen cameras (all cameras if none are named), each "
                "after a line with its camera's name, and "
                "the robot state at the latest control step, with the steps used and remaining "
                "and whether the episode is done. Does not advance the simulation."
            ),
            "inputSchema": observe,
        },
        {
            "name": "take_action",
            "description": (
                "Run one or more waypoints in a single call. Each waypoint has `action`, only the "
                "fields to change in the {part: {field: [numbers]}} format of get_doc's Action "
                "section (one of a part's control fields, such as joint_state or ee_pose), and "
                "`steps`, the control steps "
                "for which they are held while the simulator's controller moves the robot toward "
                "them. You can leave out any part, although get_doc lists every part as "
                "required, and this tool holds it. It keeps its target from the previous "
                "waypoint. In the first waypoint of a call, a gripper or hand keeps the last "
                "target it was sent in an earlier call, so a closed gripper keeps "
                "squeezing until you open it, and any other part stays at its current reading. "
                "A part left out follows the control field given to a part of the same kind, "
                "such as the other "
                "arm; when it has no target in that field, it holds its reading at that moment. "
                'So {"action": {}, "steps": 1} holds still for one step. Delta and velocity '
                "fields are zero when left out. One call takes "
                f"at most {settings.max_waypoints} waypoints and {settings.max_steps_per_call} "
                "steps; every step counts toward the step budget. Returns the steps executed, the "
                "steps used and remaining, whether the episode is done and the robot state after "
                "the last step as get_obs reads it. `arrival` compares that state with what you "
                "asked for: how far each part you moved ended from the last target you gave it, "
                "and the target of each gripper or hand next to its reading. A large error means "
                "that the part is still moving, is blocked or cannot reach the target, which some "
                "environments skip without an error. A gripper that holds an object stops above "
                "its target: it reads higher than when it closes on nothing, which need not be 0. "
                "A reading whose source in get_doc is `commanded` only repeats the target, so "
                "check that grip in the images. `info` lists the problems that the environment reported, "
                "such as a target it did not apply, with the parts and the steps of the episode. "
                "When the environment refuses a "
                "waypoint or runs fewer of its steps, the result also holds an error naming it; "
                "the waypoints before it have run "
                "and the later ones were not sent. A refusal comes without its reason: look for a "
                "pose out of reach, or fields that get_doc says cannot go together. Give "
                "`get_obs` the arguments of the get_obs tool, such as {} for every camera, to also "
                "receive its images after the last step."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "waypoints": {
                        "type": "array",
                        "items": waypoint,
                        "minItems": 1,
                        "maxItems": settings.max_waypoints,
                    },
                    "get_obs": observe,
                },
                "required": ["waypoints"],
                "additionalProperties": False,
            },
        },
        {
            "name": "finish",
            "description": (
                "End your turn when the task is done or cannot be done. The robot then holds "
                "still for the steps that are left, and the examiner scores the episode."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "status": {"type": "string", "enum": ["done", "give_up"]},
                    "summary": {"type": "string"},
                },
                "required": ["status", "summary"],
                "additionalProperties": False,
            },
        },
    ]


class SandboxTools:
    """The tools of one episode on a one-slot environment, run on the calling thread."""

    def __init__(self, env: EnvManager, settings: Settings) -> None:
        self.env, self.settings, self.action_spec = env, settings, env.action_spec
        # A service with an older SDK gives the task only in the spec.
        self.task = env.instructions[0] or env.task_specs[0].get("instruction", "")
        self.limit = int(env.task_specs[0]["max_steps"])
        vision = self._observe().get("vision") or {}
        self.cameras = [name for name, frame in vision.items() if "color" in frame]
        self.specs = tool_specs(self.cameras, settings)
        self.finish: dict[str, str] | None = None
        self._chunked = True  # until the environment reports no take_action_chunk
        # The last targets that ran for grippers and hands, which later calls keep. A reading
        # cannot stand in for them: sent as a target, it releases the grip on an object.
        self.ee_targets: Action = {}
        # The last targets that the model gave the other parts in the current call.
        self.given_targets: Action = {}
        # The problems that the environment reported in the current call.
        self.info: list[Mapping[str, Any]] = []

    @property
    def ended(self) -> bool:
        return self.finish is not None or self.done

    def call(self, name: str, arguments: Any) -> tuple[dict[str, Any] | str, dict[str, bytes]]:
        handlers = {
            "get_doc": self.get_doc,
            "get_robot_description": self.get_robot_description,
            "get_obs": self.get_obs,
            "take_action": self.take_action,
            "finish": self.finish_turn,
        }
        if name not in handlers:
            return _error("UNKNOWN_TOOL", f"No tool {name!r}; the tools are {list(handlers)}."), {}
        arguments = {} if arguments is None else arguments
        if not isinstance(arguments, dict):
            return _error("BAD_ARGUMENTS", "Arguments must be a JSON object."), {}
        try:
            return handlers[name](arguments)
        except BadArguments as problem:
            return _error("BAD_ARGUMENTS", str(problem)), {}
        except SandboxError as error:
            if not _models_mistake(error):
                raise
            return _error(error.code.value, error.message), {}

    # ---- tools -------------------------------------------------------------------------------

    def get_doc(self, arguments: dict) -> tuple[str, dict[str, bytes]]:
        _only(arguments, (), "get_doc")
        # The Calls section lists Python methods that the model cannot call.
        return _drop_section(self.env.get_doc(), "Calls"), {}

    def get_robot_description(self, arguments: dict) -> tuple[dict[str, Any], dict[str, bytes]]:
        _only(arguments, (), "get_robot_description")
        return _plain(self.env.get_robot_description(), self.settings.decimals), {}

    def get_obs(self, arguments: dict) -> tuple[dict[str, Any], dict[str, bytes]]:
        cameras = self._cameras(arguments, "get_obs")
        observation = self._observe()
        view, images = self._view(observation, cameras)
        state = _plain(observation.get("state") or {}, self.settings.decimals)
        return {**self._status(), "state": state, **view}, images

    def take_action(self, arguments: dict) -> tuple[dict[str, Any], dict[str, bytes]]:
        _only(arguments, ("waypoints", "get_obs"), "take_action")
        request = arguments.get("get_obs")
        if request is not None and not isinstance(request, dict):
            raise BadArguments('get_obs must be an object such as {} or {"cameras": [...]}.')
        cameras = [] if request is None else self._cameras(request, "get_obs")
        waypoints = self._waypoints(arguments.get("waypoints"))
        state = self._state()  # reads the step count too
        held = start = self._with_ee_targets(state)
        for where, action, _ in waypoints:  # find mistakes before anything moves
            held = self._complete(where, action, held, lambda: state)
        before, self.given_targets, self.info = self.used, {}, []
        stopped = self._send(waypoints, start)
        observation = self._observe()
        data: dict[str, Any] = dict(
            **stopped,
            executed_steps=self.used - before,
            **self._status(),
            state=_plain(observation.get("state") or {}, self.settings.decimals),
            arrival=self._arrival(observation.get("state") or {}),
        )
        if self.info:
            data["info"] = _summary(self.info)
        view, images = self._view(observation, cameras)
        return {**data, **view}, images

    def finish_turn(self, arguments: dict) -> tuple[dict[str, Any], dict[str, bytes]]:
        _only(arguments, ("status", "summary"), "finish")
        status, summary = arguments.get("status"), arguments.get("summary")
        if status not in ("done", "give_up") or not isinstance(summary, str):
            raise BadArguments("finish needs status ('done' or 'give_up') and a summary string.")
        self.finish = {"status": status, "summary": summary}
        return {"accepted": True}, {}

    # ---- after the turn ----------------------------------------------------------------------

    def hold_to_end(self) -> None:
        """Hold the robot still for the steps that are left of the budget.

        The arms stay where they are and the grippers keep their last targets,
        as in a ``take_action`` with an empty action.
        """
        state = self._state()
        if self.done:
            return
        action = self._complete("hold", {}, self._with_ee_targets(state), lambda: state)
        steps = self.settings.max_steps_per_call
        while not self.done:  # the environment stops the last chunk at the end of the budget
            ran, self.done, _ = self._run(action, steps)
            self.used += ran
            if ran < steps and not self.done:
                raise RuntimeError(f"The environment ran {ran} of {steps} steps of the final hold.")

    # ---- environment -------------------------------------------------------------------------

    def _observe(self) -> dict[str, Any]:
        """The current frame, with the step count and end of the episode that belong to it."""
        result = self.env.get_obs(env_ids=[0])
        self.used, self.done = int(result["step_counts"][0]), bool(result["dones"][0])
        return result["observations"][0]

    def _state(self) -> Action:
        """The robot state that ``get_obs`` reads now."""
        return self._observe().get("state") or {}

    def _with_ee_targets(self, state: Action) -> Action:
        """``state`` with each gripper's and hand's last target in place of its reading."""
        return {**state, **{
            part: {**state.get(part, {}), **fields} for part, fields in self.ee_targets.items()
        }}

    def _waypoints(self, waypoints: Any) -> list[tuple[str, Action, int]]:
        """Each waypoint's name in error messages, the action as given and its steps."""
        limits = self.settings
        if not isinstance(waypoints, list) or not 1 <= len(waypoints) <= limits.max_waypoints:
            raise BadArguments(f"waypoints must be a list of 1 to {limits.max_waypoints} waypoints.")
        given: list[tuple[str, Action, int]] = []
        for index, waypoint in enumerate(waypoints):
            where = f"waypoints[{index}]"
            if not isinstance(waypoint, dict):
                raise BadArguments(f"{where} must be an object with action and steps.")
            _only(waypoint, ("action", "steps"), where)
            action, steps = waypoint.get("action"), waypoint.get("steps")
            if not isinstance(action, dict):
                raise BadArguments(f"{where}.action must be an object; {{}} holds every part.")
            if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
                raise BadArguments(f"{where}.steps must be a positive integer.")
            given.append((where, action, steps))
        total = sum(steps for _, _, steps in given)
        if total > limits.max_steps_per_call:
            raise BadArguments(
                f"The waypoints take {total} steps; one call runs at most {limits.max_steps_per_call}."
            )
        return given

    def _complete(
        self, where: str, action: Action, held: Action, read_state: Callable[[], Action]
    ) -> Action:
        """The complete, checked action of one waypoint.

        The parts that ``action`` leaves out are held at ``held``, the targets
        of the waypoint before. A part that has to switch to a control field
        without a target there takes that field from ``read_state()``. Every
        other part keeps its target: a gripper holding an object must not be
        sent its reading, which would release the grip.
        """
        for part, fields in action.items():
            if not isinstance(fields, dict) or not fields:
                raise BadArguments(
                    f"{where}.action.{part} must be {{field: [numbers]}}; leave the part out to hold it."
                )
        left_out = _hold_fields(action, self.action_spec)
        switching = [part for part, fields in left_out.items() if not fields.keys() & held.get(part, {}).keys()]
        if switching:
            state = read_state()
            held = {**held, **{part: state.get(part, {}) for part in switching}}
        try:
            hold = hold_action({"state": held}, left_out)
            checked = _unit_quaternions(check_action({**action, **hold}, self.action_spec), self.action_spec)
            _within_bounds(action, checked, self.action_spec)
        except (TypeError, ValueError) as problem:
            raise BadArguments(f"{where}.action: {problem}") from None
        except SandboxError as error:
            raise BadArguments(f"{where}.action: {error.message}") from None
        return {part: {name: value.tolist() for name, value in fields.items()}
                for part, fields in checked.items()}

    def _send(self, waypoints: list[tuple[str, Action, int]], start: Action) -> dict[str, Any]:
        """Run the waypoints in order until one is refused or cut short, or the episode ends.

        ``start`` completes the first waypoint. Returns the error entry of the
        waypoint that stopped the call, or ``{}``. Errors that the model cannot
        act on are raised.
        """
        held, used = start, self.used
        for index, (where, given, steps) in enumerate(waypoints, 1):
            try:
                held = action = self._complete(where, given, held, self._state)
            except BadArguments as problem:  # a reading taken on the way cannot be a target
                return _error("BAD_ARGUMENTS", f"{problem} The waypoints before it have run.")
            try:
                ran, done, cancelled = self._run(action, steps)
            except SandboxError as error:
                if not _models_mistake(error):
                    raise
                self._observe()  # counts the steps that ran before the refusal
                self._keep_targets(given, action, self.used - used)
                return _error(error.code.value, f"{where}: {error.message}")
            used += ran
            self._keep_targets(given, action, ran)
            unsent = len(waypoints) - index
            if ran < steps or cancelled or (done and unsent):
                if done:
                    reason = "the episode ended"
                else:
                    reason = "the chunk was cancelled" if cancelled else "the environment stopped it"
                return _error(
                    "WAYPOINT_CUT_SHORT",
                    f"{where} ran {ran} of its {steps} steps: {reason}. "
                    f"Later waypoints not sent: {unsent}.",
                )
        return {}

    def _keep_targets(self, given: Action, action: Action, ran: int) -> None:
        """Remember the absolute targets of ``action`` if any of its steps ran.

        Grippers and hands keep theirs for later calls. For the other parts only
        the ones in ``given`` count: what the harness filled in is no request.
        """
        if ran == 0:
            return
        for part, fields in action.items():
            targets = {
                name: value for name, value in fields.items()
                if self.action_spec[part][name].get("mode", "absolute") == "absolute"
            }
            if part_kind(part) == "ee":
                self.ee_targets[part] = targets
            elif part in given:
                self.given_targets[part] = targets

    def _arrival(self, state: Mapping[str, Any]) -> dict[str, Any]:
        """How the reading of each part compares with its target."""
        arrival: dict[str, Any] = {}
        for part, targets in {**self.given_targets, **self.ee_targets}.items():
            for name, target in targets.items():
                if name not in state.get(part, {}):
                    continue
                reading = np.asarray(state[part][name], dtype=float)
                if part_kind(part) == "ee":
                    entry = {"target": target, "reading": reading}
                elif name in data_format.POSE_FIELDS:
                    position, rotation = _pose_error(reading, np.asarray(target, dtype=float))
                    entry = {"position_error_mm": position, "rotation_error_deg": rotation}
                else:
                    error = float(np.max(np.abs(reading - np.asarray(target, dtype=float))))
                    entry = {"largest_error": error, "unit": self.action_spec[part][name].get("unit")}
                arrival.setdefault(part, {})[name] = _plain(entry, self.settings.decimals)
        return arrival

    def _run(self, action: Action, steps: int) -> tuple[int, bool, bool]:
        """Hold ``action`` for ``steps`` steps as one ``take_action_chunk``.

        Without ``take_action_chunk``, each step is one ``take_action``. Returns
        the steps the environment ran, whether the episode is done and whether
        the chunk was cancelled.
        """
        if self._chunked:
            try:
                result = self._result(self.env.take_action_chunk([[action] * steps], env_ids=[0]))
                return result["executed_steps"][0], result["dones"][0], result["cancelled"]
            except SandboxError as error:
                if error.code != ErrorCode.UNSUPPORTED_OPERATION or not _models_mistake(error):
                    raise
                self._chunked = False
        for ran in range(1, steps + 1):
            result = self._result(self.env.take_action([action], env_ids=[0]))
            if not result["executed"][0]:
                return ran - 1, result["dones"][0], False
            if result["dones"][0]:
                return ran, True, False
        return steps, False, False

    def _result(self, result: Mapping[str, Any]) -> Mapping[str, Any]:
        """``result``, with its ``info`` kept for the current call."""
        self.info += result.get("info", ())
        return result

    def _cameras(self, arguments: Mapping[str, Any], name: str) -> list[str]:
        """The cameras that get_obs arguments name, every camera by default."""
        _only(arguments, ("cameras",), name)
        cameras = arguments.get("cameras") or self.cameras
        if not isinstance(cameras, list) or any(camera not in self.cameras for camera in cameras):
            raise BadArguments(f"cameras must be a list drawn from {self.cameras}.")
        return cameras

    def _view(
        self, observation: Mapping[str, Any], cameras: list[str]
    ) -> tuple[dict[str, Any], dict[str, bytes]]:
        """The cameras' images, with the instruction and calibration that get_obs adds."""
        vision = observation.get("vision") or {}
        data: dict[str, Any] = {}
        if observation.get("instruction") and observation["instruction"] != self.task:
            data["instruction"] = observation["instruction"]
        calibration = {
            camera: {
                key: _plain(vision[camera][key], self.settings.decimals)
                for key in sorted(data_format.CALIBRATION_FIELDS & vision[camera].keys())
            }
            for camera in cameras
        }
        if any(calibration.values()):
            data["calibration"] = calibration
        quality = self.settings.jpeg_quality
        return data, {camera: encode_image_bit(vision[camera]["color"], quality) for camera in cameras}

    def steps(self) -> dict[str, int]:
        """Steps used, the step budget and the steps remaining."""
        return {"used": self.used, "limit": self.limit, "remaining": max(self.limit - self.used, 0)}

    def _status(self) -> dict[str, Any]:
        return {"steps": self.steps(), "done": self.done}


# ---- helpers ---------------------------------------------------------------------------------


def _models_mistake(error: SandboxError) -> bool:
    """Whether the model can act on ``error``: a refused action in an episode that goes on."""
    refused = error.code in (ErrorCode.INVALID_ACTION, ErrorCode.UNSUPPORTED_OPERATION)
    # Newer SDK releases say whether the action may have run or the episode is lost.
    return refused and getattr(error, "write_state", None) not in ("pending", "lost")


def _hold_fields(given: Action, spec: Mapping[str, Any]) -> dict[str, Any]:
    """The part of the action spec in which the parts that ``given`` leaves out are held.

    A part follows the control field that ``given`` uses for a part of the same
    kind, such as the other arm. Otherwise ``hold_action`` picks its field.
    """
    chosen = {part_kind(part): fields for part, fields in given.items()}
    left_out = {}
    for part, fields in spec.items():
        if part not in given:
            names = chosen.get(part_kind(part), ())
            left_out[part] = {name: field for name, field in fields.items() if name in names} or fields
    return left_out


def _unit_quaternions(action: Action, spec: Mapping[str, Any]) -> Action:
    """``action`` with the rotations of its poses normalized, which rounding leaves off unit length."""
    for part, fields in action.items():
        for name in data_format.POSE_FIELDS & fields.keys():
            if spec[part][name].get("mode") == "velocity":  # holds no rotation
                continue
            rotation = fields[name][3:]
            norm = np.linalg.norm(rotation)
            if not 1e-6 <= norm < np.inf:
                raise ValueError(f"{part}/{name} has no usable rotation: {rotation.tolist()}.")
            rotation /= norm
    return action


def _summary(info: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The problems in ``info``, each once with the steps at which it occurred.

    A target that is held for many steps can fail at each of them.
    """
    problems: dict[str, tuple[dict[str, Any], list[int]]] = {}
    for item in info:
        details = dict(item["details"])
        details.pop("env_id", None)  # the harness drives one slot
        step = details.pop("step", None)
        problem = {"code": item["code"], "message": item["message"], **details}
        _, steps = problems.setdefault(repr(problem), (problem, []))
        if step is not None:
            steps.append(step)
    return [
        {**problem, "steps": {"first": min(steps), "last": max(steps), "count": len(steps)}} if steps else problem
        for problem, steps in problems.values()
    ]


def _plain(value: Any, digits: int) -> Any:
    """JSON values with floats rounded to ``digits`` decimal places."""
    if isinstance(value, Mapping):
        return {str(key): _plain(item, digits) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return _plain(value.tolist(), digits)
    if isinstance(value, (list, tuple)):
        return [_plain(item, digits) for item in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return round(float(value), digits) + 0.0  # + 0.0 turns -0.0 into 0.0
    return value


def _pose_error(reading: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """The distance in mm and the angle in degrees between two ``[x, y, z, qw, qx, qy, qz]`` poses."""
    first, second = (pose[3:] / np.linalg.norm(pose[3:]) for pose in (reading, target))
    # q and -q are the same rotation. This form stays exact for small angles.
    chord = min(np.linalg.norm(first - second), np.linalg.norm(first + second))
    distance = float(np.linalg.norm(reading[:3] - target[:3]))
    return distance * 1000, float(np.degrees(4 * np.arcsin(min(chord / 2, 1.0))))


def _within_bounds(given: Action, checked: Action, spec: Mapping[str, Any]) -> None:
    """Refuse values of ``given`` outside the bounds the environment declares.

    ``check_action`` leaves them to the environment, which may clip them without
    telling. The result would then show a target that was never commanded.
    """
    for part, fields in given.items():
        for name in fields:
            bounds = spec[part][name].get("bounds")
            if bounds is None:
                continue
            low, high = (np.asarray(bound, dtype=float) for bound in bounds)
            values = checked[part][name]
            if np.any(values < low) or np.any(values > high):
                raise ValueError(f"{part}/{name} must lie within {bounds}, got {values.tolist()}.")


def _drop_section(doc: str, title: str) -> str:
    """Remove the ``## title`` section of a Markdown document."""
    kept, skipping = [], False
    for line in doc.splitlines():
        if line.startswith("## "):
            skipping = line[3:].strip() == title
        if not skipping:
            kept.append(line)
    return "\n".join(kept).strip() + "\n"


def _only(arguments: Mapping[str, Any], allowed: tuple[str, ...], name: str) -> None:
    unknown = sorted(set(arguments) - set(allowed))
    if unknown:
        raise BadArguments(f"{name} does not take {unknown}; it takes {list(allowed)}.")


def _error(code: str, message: str) -> dict[str, Any]:
    return {"error": {"code": code, "message": message}}
