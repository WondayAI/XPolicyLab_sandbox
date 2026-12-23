"""Public environment metadata and local policy calls for one episode."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from robosandbox_api.access import SessionLink


def _same_spec(left, right):
    """Specs can contain arrays, such as camera calibration values."""
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_same_spec(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(_same_spec(a, b) for a, b in zip(left, right))
    return np.array_equal(left, right)


def shared_label(specs, field):
    """Resolve an optional label from slots which actually declare it."""
    value = None
    for spec in specs:
        label = spec.get(field)
        if label is None:
            continue
        if not isinstance(label, str) or not label.strip() or (value is not None and label != value):
            raise ValueError(f"Expected a shared environment-provided {field}")
        value = label
    return value


def _seed_metadata(seeds):
    return {"seed": seeds[0], "seeds": list(seeds)} if seeds else {}


class EnvManager:
    """Expose the active session link without reset or scoring privileges."""

    def __init__(self, link: SessionLink, *, seeds=None):
        self._link = link
        # A spec states the task's default budget. The session may set another one.
        self.task_specs = tuple(
            {**spec, "max_steps": limit}
            for spec, limit in zip(link.task_specs, link.max_steps_per_env, strict=True)
        )
        self.num_envs = link.num_envs
        # Only trusted local evaluation can opt into sharing its actual reset seeds.
        self.seeds = tuple(seeds or ())
        if self.seeds and len(self.seeds) != self.num_envs:
            raise ValueError("Expected one reset seed per slot")
        if not self.task_specs or len(self.task_specs) != self.num_envs:
            raise ValueError("Expected one task spec per slot")
        active = list(link.active_env_ids)
        self._schema_slot = active[0] if active else 0
        self.task_name = shared_label(self.task_specs, "task_name")
        if any(spec.get("task_name") is None for spec in self.task_specs):
            raise ValueError("Expected an environment-provided task_name")
        self.bench_name = shared_label(self.task_specs, "bench_name")
        self.env_cfg_type = shared_label(self.task_specs, "env_cfg_type")
        first = self.task_specs[self._schema_slot]["metadata"]
        self.action_spec = first["action_spec"]
        # The SDK filters visible cameras per reset frame. Inactive slots can
        # have no images at all, and never take part in this episode's inference.
        for slot in active[1:]:
            metadata = self.task_specs[slot]["metadata"]
            for key in ("robot_spec", "action_spec", "state_spec", "camera_spec"):
                if not _same_spec(metadata.get(key), first.get(key)):
                    raise ValueError(f"Standard evaluation requires a shared {key}")

    @property
    def active_env_ids(self):
        return self._link.active_env_ids

    @property
    def is_done(self):
        return self._link.is_done

    @property
    def step_counts(self):
        return self._link.step_counts

    def get_robot_description(self, slot=0):
        return self._link.get_robot_description([slot])[0]

    def get_doc(self):
        return self._link.get_doc()

    def get_obs(self, env_ids=None):
        from robosandbox_api import decode_obs_images

        result = self._link.get_obs(env_ids=env_ids)
        # Local links may carry SDK JPEGs. RPC already returns RGB arrays,
        # which the SDK decoder passes through without copying.
        decode_obs_images(result["observations"])
        return result

    def _result_of(self, send, actions, env_ids):
        """Send ``actions`` once, and ask for their result if the reply was lost."""
        from robosandbox_api import ErrorCode, SandboxError

        try:
            return send(actions, env_ids=env_ids)
        except SandboxError as error:
            request_id = error.details.get("request_id")
            # SLOT_BUSY names an earlier action. These actions were never sent.
            if error.write_state != "pending" or request_id is None or error.code == ErrorCode.SLOT_BUSY:
                raise
            return self._link.recover_action(request_id)

    def take_action(self, actions, env_ids=None):
        return self._result_of(self._link.take_action, actions, env_ids)

    def take_action_chunk(self, action_chunks, env_ids=None):
        return self._result_of(self._link.take_action_chunk, action_chunks, env_ids)

    def cancel_chunk(self, env_ids=None):
        return self._link.cancel_chunk(env_ids=env_ids)

    def model_metadata(self):
        metadata = self.task_specs[self._schema_slot]["metadata"]
        return {
            "bench_name": self.bench_name,
            "task_name": self.task_name,
            "env_cfg_type": self.env_cfg_type,
            "num_envs": self.num_envs,
            "robot_description": self.get_robot_description(self._schema_slot),
            "action_spec": deepcopy(self.action_spec),
            "state_spec": deepcopy(metadata.get("state_spec", {})),
            "camera_spec": deepcopy(metadata.get("camera_spec", {})),
            **_seed_metadata(self.seeds),
        }


class PolicyManager:
    """Initialize the model locally after the environment supplies its specs."""

    def __init__(self, model_class, config, env_manager: EnvManager):
        metadata = env_manager.model_metadata()
        reserved = set(metadata) | {"seed", "seeds", "gpu_id", "eval_batch", "protocol", "host", "port"}
        conflicts = sorted(reserved.intersection(config))
        if conflicts:
            raise ValueError(f"Remove environment settings from policy config: {conflicts}")
        allowed = getattr(model_class, "deployment_keys", None)
        if allowed is not None:
            unknown = sorted(set(config).difference(allowed), key=str)
            if unknown:
                raise ValueError(f"Unknown policy settings: {unknown}")
        limit = getattr(model_class, "max_num_envs", 1)
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError("max_num_envs must be a positive integer or None")
        if limit is not None and env_manager.num_envs > limit:
            raise ValueError(f"Policy supports at most {limit} environments")
        self.model_cfg = {**config, **metadata}
        self._session_metadata = {
            k: deepcopy(v) for k, v in metadata.items() if k not in ("seed", "seeds")
        }
        self.model = model_class(self.model_cfg)

    def bind_episode(self, env_manager: EnvManager):
        """Reuse weights only for matching tasks and robot schemas."""
        metadata = env_manager.model_metadata()
        for key, expected in self._session_metadata.items():
            if not _same_spec(expected, metadata[key]):
                raise ValueError(f"Cannot reuse the loaded policy after a change to {key}")
        self.bind_seeds(env_manager.seeds)

    def bind_seeds(self, seeds):
        # A restricted grant must never inherit the last trusted reset's seeds.
        for key in ("seed", "seeds"):
            self.model_cfg.pop(key, None)
        self.model_cfg.update(_seed_metadata(seeds))

    def reset(self):
        self.model.reset()

    def update_obs(self, obs_list, env_ids=None):
        ids = list(range(len(obs_list))) if env_ids is None else env_ids
        observations = [
            dict(obs, env_idx=idx)
            for obs, idx in zip(obs_list, ids, strict=True)
        ]
        self.model.update_obs(observations)

    def get_action(self, env_ids=None):
        """Let the model default to its currently buffered slots, in observation order."""
        return self.model.get_action(env_ids)

    def close(self):
        close = getattr(self.model, "close", None)
        if close is not None:
            close()
