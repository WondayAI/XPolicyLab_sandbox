"""Standalone, eval-only Simate_beta adapter for XPolicyLab."""

from XPolicyLab.utils.policy_io import policy_dimensions, named_observation, action_chunks
from pathlib import Path
import random

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file
import sentencepiece
import torch

from XPolicyLab.policy_template import ModelPolicy
from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root

from .history import CameraHistory
from .network import SimateBetaNetwork
from .processing import CAMERAS, action_dict, camera_image, decode_actions, prepare

POLICY_DIR = Path(__file__).resolve().parent


class Model(ModelPolicy):
    max_num_envs = None

    def __init__(self, model_cfg):
        self.model_cfg = dict(model_cfg)
        if model_cfg.get("action_type") != "joint":
            raise ValueError("Simate_beta requires action_type=joint")
        dims = policy_dimensions(model_cfg)
        if list(dims["arm_dim"]) != [6, 6] or list(dims["ee_dim"]) != [1, 1]:
            raise ValueError("Checkpoint requires two six-joint arms and scalar grippers")
        self.robot_action_dim_info = dims
        root = resolve_checkpoint_root(
            model_cfg,
            POLICY_DIR / "checkpoints",
            policy_dir=POLICY_DIR,
            explicit_keys=("checkpoint_path",),
        )
        cfg = self.model_cfg
        if cfg["architecture"] != "simate_beta_memory_ae_joint_v1" or cfg["dtype"] != "float32":
            raise ValueError("Unsupported Simate_beta deployment architecture or precision")
        self.device = torch.device(model_cfg.get("device", "cuda:0"))
        self.exec_chunk_size = int(model_cfg.get("exec_chunk_size", 10))
        if not 1 <= self.exec_chunk_size <= 50:
            raise ValueError("exec_chunk_size must be between 1 and 50")
        self.token_length = int(cfg["max_token_len"])
        self.steps = int(cfg["num_inference_steps"])
        if self.token_length <= 0 or self.steps <= 0:
            raise ValueError("Invalid inference dimensions")
        self.history = CameraHistory(cfg["history_frames"], cfg["history_interval"])
        self.tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(root / "tokenizer.model"))
        with torch.device("meta"):
            self.network = SimateBetaNetwork(cfg["history_grid_size"], cfg["history_compressor_hidden_dim"])
        with safe_open(str(root / "model.safetensors"), framework="pt", device="cpu") as handle:
            if not any(key.startswith("backbone.history_compressor.") for key in handle.keys()):
                raise ValueError("This adapter requires AE policy weights; pooling checkpoints are incompatible")
        weights = load_file(str(root / "model.safetensors"), device="cpu")
        if any(value.dtype != torch.float32 for value in weights.values()):
            raise ValueError("This release expects FP32 weights")
        self.network.load_state_dict(weights, strict=True, assign=True)
        self.network.to(self.device).eval().requires_grad_(False)
        seed = int(model_cfg.get("inference_seed") or 0)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.observations, self.latest = {}, []
        print(
            f"[Simate_beta] standalone; history={cfg['history_frames']}"
            f"x{cfg['history_interval']} steps; "
            f"exec={self.exec_chunk_size}; AE history encoder; fp32; gripper compensation=0",
            flush=True,
        )

    def update_obs(self, obs_list, env_ids=None):
        self.latest = list(range(len(obs_list))) if env_ids is None else list(env_ids)
        for index, obs in zip(self.latest, obs_list, strict=True):
            self.observations[index] = named_observation(obs)
            self.history.update(camera_image(obs, CAMERAS[0]), index)

    def _infer(self, index):
        history = self.history.frames_for(index)
        prepared, state = prepare(
            self.observations[index],
            history,
            self.tokenizer,
            self.token_length,
            self.device,
        )
        normalized = self.network(prepared, steps=self.steps)[0].cpu().numpy()
        if not np.isfinite(normalized).all():
            raise FloatingPointError("Simate_beta produced non-finite actions")
        actions = decode_actions(normalized, state)
        return [action_dict(row, self.robot_action_dim_info) for row in actions[: self.exec_chunk_size]]

    def get_action(self, env_ids=None):
        ids = self.latest if env_ids is None else env_ids
        return action_chunks([self._infer(i) for i in ids])

    def reset(self):
        self.observations.clear()
        self.latest.clear()
        self.history.reset()
