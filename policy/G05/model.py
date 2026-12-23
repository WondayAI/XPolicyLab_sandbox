from __future__ import annotations

from XPolicyLab.utils.policy_io import policy_dimensions, pack_observation, unpack_action, policy_checkpoint
import collections
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from XPolicyLab.policy_template import ModelPolicy


IMAGE_CANDIDATES = {
    "cam_high": ("cam_high", "cam_head", "cam_third_view"),
    "cam_left_wrist": ("cam_left_wrist",),
    "cam_right_wrist": ("cam_right_wrist",),
}

class Model(ModelPolicy):
    max_num_envs = None

    def __init__(self, model_cfg):
        self.model_cfg = model_cfg
        self.action_type = str(model_cfg.get("action_type", "joint"))
        if self.action_type != "joint":
            raise ValueError(f"G0.5 RoboDojo adapter supports action_type=joint, got {self.action_type}")

        self.env_cfg_type = str(model_cfg.get("env_cfg_type", "arx_x5"))
        self.embodiment_type = str(model_cfg.get("eval_embodiment") or "robodojo")
        self.action_steps = int(model_cfg.get("action_steps") or 16)
        self.default_frequency = float(model_cfg.get("frequency") or 30)
        self.inference_batch_size = max(
            1,
            int(
                model_cfg.get("inference_batch_size")
                or os.environ.get("ROBODOJO_G05_INFERENCE_BATCH_SIZE", "8")
            ),
        )

        self.robot_action_dim_info = policy_dimensions(model_cfg)
        raw_g05_root = (
            model_cfg.get("g05_root")
            or os.environ.get("G05_ROOT")
            or (Path(__file__).resolve().parent / "G05")
        )
        g05_root = Path(str(raw_g05_root)).expanduser().resolve()
        if not g05_root.exists():
            raise FileNotFoundError(f"G0.5 repo not found: {g05_root}")
        for path in (g05_root / "src", g05_root):
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))
        os.chdir(g05_root)

        ckpt_path = self._resolve_ckpt_path(model_cfg)
        requested_action_source = str(
            model_cfg.get("action_source")
            or os.environ.get("ROBODOJO_G05_ACTION_SOURCE")
            or "auto"
        )
        hydra_overrides = [
            str(item)
            for item in (model_cfg.get("hydra_overrides") or [])
            if not str(item).startswith(
                (
                    "model.model_arch.discrete_action=",
                    "model.model_arch.continuous_action=",
                    "model.model_arch.return_continuous_action=",
                    "model.processor.discrete_action=",
                )
            )
        ]
        if requested_action_source == "ar":
            hydra_overrides.extend(
                [
                    "model.model_arch.discrete_action=true",
                    "model.model_arch.continuous_action=false",
                    "model.model_arch.return_continuous_action=true",
                    "model.processor.discrete_action=true",
                ]
            )
        elif requested_action_source == "fm":
            hydra_overrides.extend(
                [
                    "model.model_arch.discrete_action=false",
                    "model.model_arch.continuous_action=true",
                    "model.model_arch.return_continuous_action=true",
                    "model.processor.discrete_action=false",
                ]
            )
        hydra_overrides.append(f"eval_embodiment={self.embodiment_type}")

        from g05.models.g05.inferencer import PolicyInferencer, resolve_processor
        from g05.utils.checkpoint.ckpt_utils import find_run_dir, load_config_from_run_dir
        from g05.utils.eval.eval_utils import filter_embodiment
        from scripts.serve_policy import build_obs_dict, setup

        run_dir = find_run_dir(str(ckpt_path))
        cfg = load_config_from_run_dir(run_dir, str(ckpt_path), hydra_overrides)
        if self.embodiment_type and "embodiment_datasets" in cfg.data:
            filter_embodiment(cfg, self.embodiment_type)

        self._build_obs_dict = build_obs_dict
        device = "cuda"
        self.policy, self.processor = setup(cfg, device=device)
        self.obs_processor = resolve_processor(self.processor, {"embodiment_type": self.embodiment_type})
        self.discrete_action = bool(
            getattr(self.policy, "discrete_action", cfg.model.model_arch.discrete_action)
        )
        self.continuous_action = bool(
            getattr(self.policy, "continuous_action", cfg.model.model_arch.continuous_action)
        )
        if requested_action_source == "auto":
            # Preserve existing joint/FM behavior while making AR-only explicit.
            requested_action_source = "fm" if self.continuous_action else "ar"
        if requested_action_source == "fm" and not self.continuous_action:
            raise ValueError("G05 action_source=fm requested but checkpoint has continuous_action=false")
        if requested_action_source == "ar" and not self.discrete_action:
            raise ValueError("G05 action_source=ar requested but checkpoint has discrete_action=false")
        if requested_action_source not in {"ar", "fm", "both"}:
            raise ValueError(f"Unsupported G05 action_source={requested_action_source!r}")
        self.action_source = requested_action_source
        self.inferencer = PolicyInferencer(
            self.policy,
            self.processor,
            device=device,
            action_source=self.action_source,
        )
        print(
            f"[G05] loaded ckpt={ckpt_path} run_dir={run_dir} "
            f"embodiment={self.embodiment_type} "
            f"inference_batch_size={self.inference_batch_size} "
            f"num_obs_steps={getattr(self.processor, 'num_obs_steps', 1)} "
            f"action_source={self.action_source} "
            f"discrete_action={self.discrete_action} "
            f"continuous_action={self.continuous_action}"
        )

    def _resolve_ckpt_path(self, model_cfg) -> Path:
        path = policy_checkpoint(model_cfg, __file__)
        if path.is_file():
            return path
        if not path.is_dir():
            raise FileNotFoundError(f"G0.5 checkpoint path not found: {path}")

        candidates = [path / "last.pt"]
        candidates.extend(sorted((path / "checkpoints").glob("step_*.pt"), key=_step_sort_key))
        candidates.extend(sorted(path.glob("**/step_*.pt"), key=_step_sort_key))
        candidates.extend(path.glob("model_state_dict.pt"))
        for candidate in reversed(candidates):
            if candidate.is_file():
                return candidate.resolve()
        raise FileNotFoundError(f"No G0.5 .pt checkpoint found under {path}")

    def reset(self):
        steps = int(self.obs_processor.num_obs_steps)
        raw = os.environ.get("ROBODOJO_G05_OBS_OFFSETS")
        self.offsets = ([int(v) for v in raw.strip("[]").split(",")] if raw else list(range(1 - steps, 1)))
        if len(self.offsets) != steps or self.offsets[-1] != 0 or self.offsets != sorted(self.offsets):
            raise ValueError(f"G05 needs {steps} observation offsets ending at 0, got {self.offsets}")
        self.history = collections.defaultdict(lambda: collections.deque(maxlen=1 - min(self.offsets)))

    def update_obs(self, obs_list, env_ids=None):
        self.ids = list(range(len(obs_list))) if env_ids is None else list(env_ids)
        for i, obs in zip(self.ids, obs_list, strict=True):
            self.history[i].append(self._to_g05_raw_obs(obs))

    def _prepare_history(self, history):
        data = self._build_obs_dict(history[-1], self.processor)
        if len(self.offsets) > 1:
            # The upstream builder repeats the current frame. Replace its time
            # axis with actual samples, clamping pre-episode times to frame 0.
            samples = [history[max(0, len(history) - 1 + offset)] for offset in self.offsets]
            for field in ("images", "state"):
                for key, template in data[field].items():
                    values = np.stack([obs[field][key] for obs in samples])
                    data[field][key] = torch.as_tensor(values, dtype=template.dtype)
        return data

    def get_action(self, env_ids=None):
        ids = self.ids if env_ids is None else env_ids
        obs_dicts = [self._prepare_history(self.history[i]) for i in ids]
        batch_size = self.inference_batch_size
        actions = []
        for start in range(0, len(obs_dicts), batch_size):
            actions.extend(self.inferencer.infer(obs_dicts[start : start + batch_size]))
        return [self._format_action_chunk(action) for action in actions]

    def _format_action_chunk(self, action) -> list[dict[str, np.ndarray]]:
        action.pop("_cot_text", None)
        action.pop("_absent_keys", None)

        parts = {key: _to_horizon_array(value) for key, value in action.items()}
        left_key = "left_arm" if "left_arm" in parts else "left_control"
        right_key = "right_arm" if "right_arm" in parts else "right_control"
        required = [left_key, "left_gripper", right_key, "right_gripper"]
        missing = [key for key in required if key not in parts]
        if missing:
            raise KeyError(f"G05 action output missing keys {missing}; available={sorted(parts)}")
        horizon = min(self.action_steps, min(parts[key].shape[0] for key in required))
        result = []
        for t in range(horizon):
            packed = np.concatenate(
                [
                    parts[left_key][t],
                    parts["left_gripper"][t],
                    parts[right_key][t],
                    parts["right_gripper"][t],
                ],
                axis=-1,
            ).astype(np.float32)
            result.append(
                unpack_action(
                    packed,
                    self.action_type,
                    self.robot_action_dim_info,
                )
            )
        return result

    def _to_g05_raw_obs(self, obs: dict[str, Any]) -> dict[str, Any]:
        packed_state = pack_observation(
            obs,
            self.action_type,
            self.robot_action_dim_info,
        ).astype(np.float32)

        instruction = obs.get("instruction", obs.get("instructions", self.model_cfg.get("task_name", "")))
        if isinstance(instruction, (list, tuple)):
            instruction = instruction[0] if instruction else ""

        images = self._build_raw_images(obs)
        state = self._build_raw_state(packed_state)
        return {
            "images": images,
            "state": state,
            "task": str(instruction),
            "frequency": float(obs.get("metadata", {}).get("frequency_hz", self.default_frequency)),
            "embodiment_type": self.embodiment_type,
        }

    def _build_raw_state(self, packed_state: np.ndarray) -> dict[str, np.ndarray]:
        """Map RoboDojo joint-state names to the state keys expected by the active G05 processor."""
        shape_meta = self.obs_processor.shape_meta
        expected = {m.get("key") for m in shape_meta.get("state", []) if isinstance(m, dict)}
        if {"left_control", "left_gripper", "right_control", "right_gripper"}.issubset(expected):
            return {
                "left_control": packed_state[0:6],
                "left_gripper": packed_state[6:7],
                "right_control": packed_state[7:13],
                "right_gripper": packed_state[13:14],
            }
        return {
            "left_arm": packed_state[0:6],
            "left_gripper": packed_state[6:7],
            "right_arm": packed_state[7:13],
            "right_gripper": packed_state[13:14],
        }

    def _build_raw_images(self, obs: dict[str, Any]) -> dict[str, np.ndarray]:
        """Map RoboDojo camera names to the image keys expected by the active G05 processor.

        Older G05 runs used RoboDojo-native keys:
          cam_high, cam_left_wrist, cam_right_wrist
        G05 checkpoints use canonical schema keys:
          exterior_rgb, left_wrist_rgb, right_wrist_rgb
        """
        shape_meta = self.obs_processor.shape_meta
        expected = {m.get("key") for m in shape_meta.get("images", []) if isinstance(m, dict)}
        if {"exterior_rgb", "left_wrist_rgb", "right_wrist_rgb"}.issubset(expected):
            return {
                "exterior_rgb": self._extract_image(obs, "cam_high"),
                "left_wrist_rgb": self._extract_image(obs, "cam_left_wrist"),
                "right_wrist_rgb": self._extract_image(obs, "cam_right_wrist"),
            }
        return {
            "cam_high": self._extract_image(obs, "cam_high"),
            "cam_left_wrist": self._extract_image(obs, "cam_left_wrist"),
            "cam_right_wrist": self._extract_image(obs, "cam_right_wrist"),
        }

    def _extract_image(self, obs: dict[str, Any], g05_key: str) -> np.ndarray:
        vision = obs.get("vision") or {}
        for candidate in IMAGE_CANDIDATES[g05_key]:
            view = vision.get(candidate)
            if isinstance(view, dict):
                if "color" in view:
                    return _as_chw_uint8(view["color"])
                if "colors" in view:
                    return _as_chw_uint8(view["colors"])
            elif view is not None:
                return _as_chw_uint8(view)
        raise KeyError(f"Missing image for {g05_key}; tried {IMAGE_CANDIDATES[g05_key]}")


def _step_sort_key(path: Path) -> int:
    stem = path.stem
    if stem.startswith("step_"):
        try:
            return int(stem.split("_", 1)[1])
        except ValueError:
            return -1
    return -1




def _as_chw_uint8(value) -> np.ndarray:
    arr = np.asarray(value)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim != 3:
        raise ValueError(f"image must be 3D, got shape={arr.shape}")
    if arr.shape[0] == 3:
        chw = arr
    elif arr.shape[-1] == 3:
        chw = np.transpose(arr, (2, 0, 1))
    else:
        raise ValueError(f"image must have 3 channels, got shape={arr.shape}")
    return np.ascontiguousarray(chw.astype(np.uint8, copy=False))


def _to_horizon_array(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    arr = np.asarray(value, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"action part must be [H,D], got shape={arr.shape}")
    return arr
