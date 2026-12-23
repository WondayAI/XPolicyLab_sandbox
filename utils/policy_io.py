"""Map RoboSandbox parts to the feature order used by robot checkpoints."""

import re
from pathlib import Path

import numpy as np

from .process_data import _validate_config, get_robot_action_dim_info


def policy_dimensions(config):
    return get_robot_action_dim_info(
        config["robot_description"], action_spec=config["action_spec"], state_spec=config["state_spec"]
    )


def _fields(action_type, dimensions):
    arms, hands, count = _validate_config(action_type, dimensions, "obs")
    prefixes = ("",) if count == 1 else ("left_", "right_")
    for prefix, arm, hand in zip(prefixes, arms, hands, strict=True):
        yield prefix + "arm", "joint_state" if action_type == "joint" else "ee_pose", arm
        if hand:
            yield prefix + "ee", "joint_state", hand


def pack_observation(obs, action_type, robot_action_dim_info):
    parts = []
    for part, field, width in _fields(action_type, robot_action_dim_info):
        value = np.asarray(obs["state"][part][field])
        if value.shape != (width,):
            raise ValueError(f"Expected {part}.{field} shape ({width},), got {value.shape}")
        parts.append(value)
    return np.concatenate(parts)


def unpack_action(packed_state, action_type, robot_action_dim_info):
    """Split a vector or chunk using the checkpoint's joint or pose encoding."""
    values = np.asarray(packed_state)
    fields = list(_fields(action_type, robot_action_dim_info))
    width = sum(size for _, _, size in fields)
    if values.ndim not in (1, 2) or values.shape[-1] != width:
        raise ValueError(f"Expected {action_type} vector or chunk of width {width}, got {values.shape}")

    def split(row):
        action = {}
        offset = 0
        for part, field, size in fields:
            action[part] = {field: row[offset:offset + size]}
            offset += size
        return action

    return split(values) if values.ndim == 1 else [split(row) for row in values]


# Some upstream encoders use named features instead of a single packed vector.
_FEATURES = {
    prefix + feature: (prefix + part, field)
    for prefix in ("", "left_", "right_")
    for feature, part, field in (
        ("arm_joint_state", "arm", "joint_state"),
        ("ee_pose", "arm", "ee_pose"),
        ("ee_joint_state", "ee", "joint_state"),
    )
}


def named_observation(obs):
    state = obs["state"]
    features = {key: state[part][field] for key, (part, field) in _FEATURES.items()
                if part in state and field in state[part]}
    return {**obs, "state": features}


def action_from_features(features):
    action = {}
    for key, value in features.items():
        part, field = _FEATURES[key]
        action.setdefault(part, {})[field] = value
    return action


def action_chunks(chunks):
    return [[action_from_features(step) for step in chunk] for chunk in chunks]


def policy_checkpoint(config, source):
    from .checkpoint_resolver import resolve_checkpoint_root

    directory = Path(source).resolve().parent
    return resolve_checkpoint_root(config, directory / "checkpoints", policy_dir=directory)


def latest_numbered(root, pattern):
    """Select the highest numbered checkpoint, including unpadded step names."""
    paths = [p for p in root.glob(pattern) if re.search(r"\d+", str(p.relative_to(root)))]
    if not paths:
        raise FileNotFoundError(f"No checkpoints matching {pattern} under {root}")
    return max(paths, key=lambda path: int(re.findall(r"\d+", str(path.relative_to(root)))[-1]))


def vla_checkpoint(config, source):
    """StarVLA and EventVLA publish final weights and numbered training steps."""
    directory = Path(source).resolve().parent
    name = config.get("ckpt_name")
    runs = directory / "results" / "Checkpoints"
    if name and not config.get("checkpoint_path") and (runs / name).is_dir():
        root = runs / name
    else:
        root = policy_checkpoint(config, source)
    if root.is_file():
        return root
    weights = [p for folder in ("final_model", "checkpoints") for p in (root / folder).glob("*")
               if p.suffix in (".pt", ".safetensors")]
    if not weights:
        raise FileNotFoundError(f"No .pt or .safetensors weights under {root}")
    return max(weights, key=lambda p: (p.parent.name == "final_model", [int(i) for i in re.findall(r"\d+", p.name)]))
