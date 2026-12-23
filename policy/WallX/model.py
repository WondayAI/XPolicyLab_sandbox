"""Wall-X keyframe memory, recorded on every control step for each slot."""

from XPolicyLab.utils.policy_io import policy_dimensions, named_observation, action_chunks
import os
from .memory_client import KFMemClientState
from pathlib import Path

import numpy as np
from XPolicyLab.policy_template import ModelPolicy
from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root

#: The checkpoint predicts this many steps; the client replays the first half.
DEFAULT_ACTION_CHUNK = 32
DEFAULT_REPLAN = 16

#: Memory knobs that are safe to pin from deploy.yml; null keeps the checkpoint.
_MEMORY_KEYS = ("capacity", "num_candidates", "select_stride", "write_tail")

#: Action keys this checkpoint emits (dual arm, EE pose, native RoboDojo layout).
_EE_ACTION_KEYS = {
    "left_ee_pose": 7,
    "right_ee_pose": 7,
    "left_ee_joint_state": 1,
    "right_ee_joint_state": 1,
}


class Model(ModelPolicy):
    max_num_envs = None

    def __init__(self, model_cfg):
        super().__init__()
        self.model_cfg = dict(model_cfg or {})
        self.env_cfg_type = self.model_cfg.get("env_cfg_type")
        self.action_type = self.model_cfg.get("action_type")

        # Robot dimensions come from the shared lookup, never from a local table.
        self.robot_action_dim_info = policy_dimensions(model_cfg)
        self._check_action_layout()

        checkpoint_path = self._resolve_checkpoint()
        policy_config, memory_overrides = self._policy_config(checkpoint_path)

        from wall_x.serving.robodojo.memory_policy import (
            KeyframeMemoryRoboDojoPolicy,
        )
        from wall_x.serving.robodojo.policy import build_infer_config

        infer_config = build_infer_config(policy_config)
        self.policy = KeyframeMemoryRoboDojoPolicy(
            policy_config, infer_config, memory_overrides=memory_overrides
        )
        self.model = self.policy
        self.horizon = policy_config.action_chunk_length
        self.replan_steps = policy_config.replan_steps
        if not 0 < self.replan_steps <= self.horizon:
            raise ValueError(f"Invalid WallX replan interval {self.replan_steps} for horizon {self.horizon}")
        print(
            f"[Model] WallX ready: ckpt={checkpoint_path} "
            f"chunk={policy_config.action_chunk_length} "
            f"replan={policy_config.replan_steps} "
            f"memory={sorted(memory_overrides) or 'checkpoint defaults'}"
        )

    # ------------------------------------------------------------------
    # configuration
    # ------------------------------------------------------------------
    def _check_action_layout(self):
        if self.action_type != "ee":
            raise ValueError(
                "WallX emits native EE-pose actions; deploy with action_type=ee "
                f"(got {self.action_type!r})"
            )
        ee_dim = self.robot_action_dim_info.get("ee_dim") or []
        if len(ee_dim) != 2 or any(int(dim) != 1 for dim in ee_dim):
            raise ValueError(
                "WallX expects a dual-arm EE robot (ee_dim [1, 1]), got "
                f"{self.robot_action_dim_info}"
            )

    def _resolve_checkpoint(self):
        explicit = os.environ.get("WALLX_CHECKPOINT") or self.model_cfg.get("checkpoint_path")
        if explicit:
            return str(explicit)
        policy_dir = Path(__file__).resolve().parent
        return str(
            resolve_checkpoint_root(
                self.model_cfg, policy_dir / "checkpoints", policy_dir=policy_dir
            )
        )

    def _policy_config(self, checkpoint_path):
        from wall_x.serving.robodojo.policy import RoboDojoPolicyConfig

        action_chunk = self.model_cfg.get("action_chunk_length", DEFAULT_ACTION_CHUNK)
        config = RoboDojoPolicyConfig(
            checkpoint_path=checkpoint_path,
            train_config_path=os.environ.get("WALLX_TRAIN_CONFIG") or self.model_cfg.get("train_config_path"),
            norm_key=self.model_cfg.get("norm_key", "ex_normal"),
            model_device=self.model_cfg.get("device", "cuda:0"),
            robot_type=self.model_cfg.get("robot_type", "desktop"),
            action_horizon=self.model_cfg.get("action_horizon"),
            num_inference_timesteps=int(self.model_cfg.get("num_inference_timesteps", 10)),
            action_start_index=int(self.model_cfg.get("action_start_index", 0)),
            replan_steps=int(self.model_cfg.get("replan_steps", DEFAULT_REPLAN)),
            action_chunk_length=None if action_chunk is None else int(action_chunk),
            image_resize=self.model_cfg.get("image_resize", "serving"),
            default_instruction=self.model_cfg.get("default_instruction", ""),
        )
        overrides = {
            key: int(self.model_cfg[key])
            for key in _MEMORY_KEYS
            if self.model_cfg.get(key) is not None
        }
        return config, overrides

    def _validate_actions(self, actions):
        for action in actions:
            if set(action) != set(_EE_ACTION_KEYS):
                raise ValueError(f"unexpected action keys: {sorted(action)}")
            for name, dim in _EE_ACTION_KEYS.items():
                array = np.asarray(action[name])
                if array.shape != (dim,) or not np.isfinite(array).all():
                    raise ValueError(f"invalid action entry: {name}")
        return actions

    def reset(self):
        self.memory = {}
        self.frames = {}
        self.observations = {}

    def update_obs(self, obs_list, env_ids=None):
        self.ids = list(range(len(obs_list))) if env_ids is None else list(env_ids)
        for i, obs in zip(self.ids, obs_list, strict=True):
            if i not in self.memory:
                memory = KFMemClientState(f"slot-{i}", capacity=self.model_cfg["capacity"])
                memory.reset(self.policy.reset())
                self.memory[i] = memory
                self.frames[i] = 0
            else:
                self.frames[i] += 1
            self.memory[i].record_frame(self.frames[i], obs["vision"]["cam_head"]["color"])
            self.observations[i] = named_observation(obs)

    def get_action(self, env_ids=None):
        ids = self.ids if env_ids is None else env_ids
        requests = []
        for i in ids:
            frame = self.frames[i]
            requests.append({
                **self.observations[i], "task_id": self.model_cfg["task_name"], "sim_frame": frame,
                "kfmem_client_state_v1": self.memory[i].request_state(frame),
                "kfmem_history": self.memory[i].history(frame),
            })
        chunks = []
        for i, result in zip(ids, self.policy.infer_batch(requests), strict=True):
            actions = self._validate_actions(result["actions"])
            if len(actions) != self.horizon:
                raise ValueError(f"WallX slot {i} returned {len(actions)} actions, expected {self.horizon}")
            self.memory[i].accept_result(result["kfmem_state"])
            chunks.append(actions[:self.replan_steps])
        return action_chunks(chunks)
