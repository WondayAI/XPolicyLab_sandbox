import json
from XPolicyLab.utils.policy_io import policy_dimensions, pack_observation, unpack_action
from pathlib import Path
from typing import Any
import numpy as np
from XPolicyLab.policy_template import ModelPolicy
from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root

POLICY_DIR = Path(__file__).resolve().parent


def _is_none_like(value: Any) -> bool:
    if value is None:
        return True
    return isinstance(value, str) and value.strip().lower() in {"", "none", "null"}


def _standardize_rgb(image: np.ndarray) -> np.ndarray:
    """RoboSandbox provides decoded RGB. retain native camera sizes for VPP2."""
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"Expected HWC image with 3 channels, got {image.shape}")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def _get_instruction(obs: dict, fallback: str) -> str:
    value = obs.get("task_instruction")
    if value is None:
        value = obs.get("instruction", obs.get("instructions"))
    if isinstance(value, (list, tuple)):
        return str(value[0]) if value else fallback
    if value is None:
        return fallback
    if hasattr(value, "item"):
        value = value.item()
    text = str(value).strip()
    return text if text else fallback


def _validate_bundle(bundle, wan):
    manifest = json.loads((bundle / 'manifest.json').read_text())
    if manifest.get('format') != 'vpp2-robodojo-bundle-v1' or manifest.get('step') != 100000:
        raise ValueError('Select the paired joint2b_s100000 bundle for this release')
    for name in ['action.pt', 'video.pt', 'dataset_stats.json']:
        path = bundle / name
        if not path.is_file() or path.stat().st_size != manifest['files'][name]:
            raise ValueError(f'Missing or incomplete bundle file: {path}')
    for name in ['Wan2.1_VAE.pth', 'models_t5_umt5-xxl-enc-bf16.pth',
                 'models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth', 'google/umt5-xxl/tokenizer_config.json']:
        if not (wan / name).is_file():
            raise FileNotFoundError(wan / name)


class Model(ModelPolicy):
    max_num_envs = 1

    def __init__(self, model_cfg):
        model_cfg = dict(model_cfg)
        if _is_none_like(model_cfg.get("ckpt_name")):
            model_cfg["ckpt_name"] = "joint2b_s100000"
        cleaned = {key: value for key, value in model_cfg.items() if not _is_none_like(value)}
        bundle = resolve_checkpoint_root(
            cleaned, POLICY_DIR / "checkpoints", policy_dir=POLICY_DIR,
            explicit_keys=("checkpoint_path", "ckpt_setting"),
        )
        if bundle.is_file():
            model_cfg["checkpoint_path"] = str(bundle)
            bundle = bundle.parent
        elif not _is_none_like(model_cfg.get("checkpoint_path")):
            path = Path(model_cfg["checkpoint_path"]).expanduser()
            path = path if path.is_absolute() else POLICY_DIR / path
            if path.is_dir():
                model_cfg["checkpoint_path"] = str(path / "action.pt")
        defaults = {
            "checkpoint_path": bundle / "action.pt",
            "video_checkpoint_path": bundle / "video.pt",
            "dataset_stats_path": bundle / "dataset_stats.json",
            "wan_model_dir": POLICY_DIR / "checkpoints/Wan2.1-I2V-14B-480P",
        }
        for key, value in defaults.items():
            if _is_none_like(model_cfg.get(key)):
                model_cfg[key] = str(value)
            path = Path(model_cfg[key]).expanduser()
            model_cfg[key] = str((POLICY_DIR / path).resolve() if not path.is_absolute() else path)
        for key, expected in (("history_stride", 25), ("video_seed_offset", 1000003), ("action_horizon", 32)):
            if int(model_cfg.get(key, expected)) != expected:
                raise ValueError(f"This release requires {key}={expected}")
        self.model_cfg = dict(model_cfg)
        self.action_type = self.model_cfg["action_type"]
        if (
            self.action_type != "ee"
            or self.model_cfg.get("deployment_adapter", "robodojo_ee16") != "robodojo_ee16"
        ):
            raise ValueError("This adapter only supports RoboDojo EE16")
        self.env_cfg_type = self.model_cfg["env_cfg_type"]
        self.action_horizon = 1
        self.replan_steps = int(self.model_cfg.get("replan_steps") or 24)
        self.default_instruction = str(
            self.model_cfg.get("default_instruction")
            or self.model_cfg.get("prompt")
            or "follow the instruction"
        )
        self.deployment_adapter = (
            str(self.model_cfg.get("deployment_adapter") or "robodojo_ee16").strip().lower()
        )
        if self.env_cfg_type != "arx_x5":
            raise ValueError("VPP2 requires an arx_x5 robot")
        self.robot_action_dim_info = policy_dimensions(model_cfg)
        if (len(self.robot_action_dim_info["arm_dim"]) != 2
                or self.robot_action_dim_info["ee_dim"] != [1, 1]):
            raise ValueError("The checkpoint requires two arms with one gripper value each")
        # The shared packer interprets arm_dim literally, also for action_type=ee.
        # Robot metadata stores joint DOFs; XPolicyLab's EE schema is xyz + wxyz.
        self.pose_dim_info = dict(
            self.robot_action_dim_info,
            arm_dim=[7 for _ in self.robot_action_dim_info["arm_dim"]],
        )
        self.last_obs = None
        self.last_instruction = self.default_instruction
        self.model = None
        checkpoint_path = self.model_cfg.get("checkpoint_path") or self.model_cfg.get(
            "ckpt_setting"
        )
        dataset_stats_path = self.model_cfg.get("dataset_stats_path")
        if _is_none_like(checkpoint_path):
            raise FileNotFoundError(
                "VPP2 requires checkpoint_path/ckpt_setting for real deployment."
            )
        if _is_none_like(dataset_stats_path):
            raise FileNotFoundError("VPP2 requires dataset_stats_path for real deployment.")
        _validate_bundle(bundle, Path(model_cfg["wan_model_dir"]))
        from vpp2.policy import get_model

        upstream_cfg = dict(self.model_cfg, seed=model_cfg["inference_seed"])
        upstream_cfg["ckpt_setting"] = str(Path(checkpoint_path).expanduser().resolve())
        upstream_cfg["dataset_stats_path"] = str(Path(dataset_stats_path).expanduser().resolve())
        self.model = get_model(upstream_cfg)
        self.action_horizon = int(self.model.action_horizon)
        self.replan_steps = int(self.model.replan_steps)

    def _pack_robodojo_ee16_state(self, obs: dict) -> np.ndarray:
        return np.asarray(pack_observation(
            obs, self.action_type, self.pose_dim_info,
        ), dtype=np.float32)

    def _unpack_robodojo_ee16_actions(self, actions: np.ndarray):
        packed = np.asarray(actions, dtype=np.float32)
        if packed.ndim == 1:
            packed = packed[None, :]
        if packed.ndim != 2:
            raise ValueError(f"Expected action matrix, got {packed.shape}")
        return unpack_action(packed, self.action_type, self.pose_dim_info)

    def _encode_observation(self, obs: dict) -> dict:
        vision = obs["vision"]
        adapted = {
            "env_idx": 0,
            "observation": {
                "head_camera": {
                    "rgb": _standardize_rgb(vision["cam_head"]["color"])
                },
                "left_camera": {
                    "rgb": _standardize_rgb(vision["cam_left_wrist"]["color"])
                },
                "right_camera": {
                    "rgb": _standardize_rgb(vision["cam_right_wrist"]["color"])
                },
            },
            "joint_action": {"vector": self._pack_robodojo_ee16_state(obs)},
        }
        return adapted

    def update_obs(self, obs_list, env_ids=None):
        obs, = obs_list
        self.last_obs = self._encode_observation(obs)
        self.last_instruction = _get_instruction(obs, self.default_instruction)
        self.model.observe(self.last_obs)

    def _infer_actions(self, obs, instruction):
        if obs is None:
            raise ValueError("No observation is available. Call update_obs() before get_action().")
        action_chunk = self.model._infer_action_chunk(obs, instruction)
        action_chunk = np.asarray(action_chunk, dtype=np.float32)
        if action_chunk.ndim == 1:
            action_chunk = action_chunk[None, :]
        n_exec = min(self.replan_steps, action_chunk.shape[0])
        action_chunk = action_chunk[:n_exec]
        return self._unpack_robodojo_ee16_actions(action_chunk)

    def get_action(self, env_ids=None):
        return [self._infer_actions(self.last_obs, self.last_instruction)]

    def reset(self):
        self.last_obs = None
        self.last_instruction = self.default_instruction
        self.model.reset()
