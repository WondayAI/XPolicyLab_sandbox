"""XPolicyLab adapter for Focus-VLWA closed-loop inference."""

from __future__ import annotations

from XPolicyLab.utils.policy_io import policy_dimensions, pack_observation, unpack_action
from collections import defaultdict
import dataclasses
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from XPolicyLab.policy_template import ModelPolicy
from XPolicyLab.utils.checkpoint_resolver import candidate_checkpoint_roots

from .replan import replan_steps_from_env, slice_action_chunk

_POLICY_DIR = Path(__file__).resolve().parent
_CHECKPOINTS_DIR = _POLICY_DIR / "checkpoints"


def _configure_focus_vlwa_import(model_cfg: dict[str, Any]) -> None:
    configured = os.environ.get("FOCUS_VLWA_SOURCE") or model_cfg.get("focus_vlwa_source")
    if not configured:
        from ._source import configure_source

        configure_source()
        return
    source = Path(configured).expanduser()
    if not source.is_absolute():
        source = _POLICY_DIR / source
    source = source.resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Focus-VLWA source directory not found: {source}")
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))


def _resolve_checkpoint(model_cfg: dict[str, Any]) -> Path:
    cli_checkpoint = model_cfg.get("ckpt_name")
    if cli_checkpoint and Path(str(cli_checkpoint)).is_absolute():
        checkpoint = Path(str(cli_checkpoint))
        if not (checkpoint / "model.safetensors").is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        return checkpoint
    candidates = candidate_checkpoint_roots(
        model_cfg,
        _CHECKPOINTS_DIR,
        policy_dir=_POLICY_DIR,
        explicit_keys=("model_path", "checkpoint_path"),
    )
    if not candidates:
        raise ValueError("model_path or ckpt_name is required for FocusVLWA")
    checkpoint = next((path for path in candidates if (path / "model.safetensors").is_file()), candidates[0])
    if not (checkpoint / "model.safetensors").is_file():
        raise FileNotFoundError(f"Focus-VLWA checkpoint not found: {checkpoint}")
    return checkpoint


class Model(ModelPolicy):
    """Adapt Focus-VLWA chunk inference to the XPolicyLab model contract."""
    max_num_envs = None

    def __init__(self, model_cfg: dict[str, Any]):
        if not torch.cuda.is_available():
            raise RuntimeError("FocusVLWA closed-loop inference requires a CUDA GPU")
        _configure_focus_vlwa_import(model_cfg)
        from focus_vlwa.configs.model import load_model_config
        from focus_vlwa.inference import FocusVLWAPolicy

        self.task_name = str(model_cfg["task_name"])
        self.action_type = model_cfg.get("action_type", "joint")
        self.robot_action_dim_info = policy_dimensions(model_cfg)
        self.replan_steps = replan_steps_from_env()
        checkpoint = _resolve_checkpoint(model_cfg)
        config = load_model_config(checkpoint)
        history_mode = os.environ.get("FOCUS_VLWA_HISTORY_MODE") or model_cfg.get("history_mode")
        if history_mode != "head_history":
            raise ValueError(f"Unsupported ME_Brain_1 history mode {history_mode!r}")
        config = dataclasses.replace(config, history_mode=history_mode)
        max_token_len = os.environ.get("FOCUS_VLWA_MAX_TOKEN_LEN") or model_cfg.get("max_token_len")
        if max_token_len is not None:
            config = dataclasses.replace(config, max_token_len=int(max_token_len))
        self.policy = FocusVLWAPolicy(
            checkpoint,
            config=config,
            device="cuda",
            tokenizer_path=model_cfg.get("tokenizer_path"),
            asset_id=model_cfg.get("asset_id", "arx_x5_sim"),
            num_steps=int(model_cfg.get("num_inference_steps", 10)),
        )
        self.model = self.policy

    def reset(self):
        from focus_vlwa.data.head_history import HeadHistoryBuffer

        self.history = defaultdict(HeadHistoryBuffer)
        self.observations = {}

    def update_obs(self, obs_list, env_ids=None):
        ids = range(len(obs_list)) if env_ids is None else env_ids
        self.observations = dict(zip(ids, obs_list, strict=True))
        for i, obs in self.observations.items():
            history = self.history[i]
            history.observe(history.next_step, obs["vision"]["cam_head"]["color"])

    def get_action(self, env_ids=None):
        chunks = []
        for i in self.observations if env_ids is None else env_ids:
            history = self.history[i]
            item = encode_observation(self.observations[i], self.action_type, self.robot_action_dim_info,
                                      default_prompt=self.task_name.replace("_", " "))
            item.update(history.pack(history.next_step - 1))
            actions = self.policy.infer(item)["actions"]
            chunk = unpack_action(actions, self.action_type, self.robot_action_dim_info)
            chunks.append(slice_action_chunk(chunk, self.replan_steps))
        return chunks


def encode_observation(observation, action_type, robot_action_dim_info, *, default_prompt):
    vision = observation["vision"]
    images = {
        "cam_high": ensure_chw_uint8(vision["cam_head"]["color"]),
        "cam_left_wrist": ensure_chw_uint8(vision["cam_left_wrist"]["color"]),
        "cam_right_wrist": ensure_chw_uint8(vision["cam_right_wrist"]["color"]),
    }
    state = pack_observation(observation, action_type, robot_action_dim_info).astype(np.float32)
    return {"state": state, "images": images, "prompt": observation["instruction"] or default_prompt}




def ensure_chw_uint8(image: Any) -> np.ndarray:
    """Return decoded RGB pixels as a contiguous CHW uint8 array."""
    array = np.asarray(image)
    if array.ndim != 3:
        raise ValueError(f"Expected a rank-three image, got {array.shape}")
    if np.issubdtype(array.dtype, np.floating):
        array = (np.clip(array, 0.0, 1.0) * 255.0).astype(np.uint8)
    elif array.dtype != np.uint8:
        array = array.astype(np.uint8)
    if array.shape[-1] in (1, 3):
        array = np.transpose(array, (2, 0, 1))
    elif array.shape[0] not in (1, 3):
        raise ValueError(f"Unsupported image shape: {array.shape}")
    return np.ascontiguousarray(array)
