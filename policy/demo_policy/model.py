"""Reference policy that holds every active robot's current pose."""

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.process_data import get_robot_action_dim_info


def _select_action_spec(action_spec, action_type):
    if action_type is None:
        return action_spec
    from robosandbox_api import part_kind

    arm_field = {"joint": "joint_state", "ee": "ee_pose"}.get(action_type)
    if arm_field is None:
        raise ValueError(f"Unsupported action_type: {action_type!r}")
    selected = {}
    for part, fields in action_spec.items():
        if part_kind(part) == "arm":
            if arm_field not in fields:
                raise ValueError(f"Action spec for {part!r} does not support {arm_field!r}")
            selected[part] = {arm_field: fields[arm_field]}
        else:
            selected[part] = fields
    return selected


class Model(ModelTemplate):
    # Use 1 for a policy that only supports a single environment.
    max_num_envs = None

    def __init__(self, model_cfg):
        super().__init__()
        from robosandbox_api import action_dim

        self.model_cfg = model_cfg
        self.action_type = model_cfg.get("action_type")
        self.action_spec = _select_action_spec(model_cfg["action_spec"], self.action_type)
        self.action_horizon = model_cfg.get("action_horizon", 2)
        if type(self.action_horizon) is not int or self.action_horizon < 1:
            raise ValueError("action_horizon must be a positive integer")

        self.robot_action_dim_info = get_robot_action_dim_info(
            model_cfg["robot_description"], action_spec=model_cfg["action_spec"],
            state_spec=model_cfg.get("state_spec"),
        )
        self.action_dim = action_dim(self.action_spec)
        self.obs_buffer = {}

    def reset(self):
        self.obs_buffer.clear()

    def update_obs(self, obs_list):
        """Keep the latest frame for each active slot, keyed by its original ID."""
        self.obs_buffer = {obs["env_idx"]: obs for obs in obs_list}

    def get_action(self, env_ids=None):
        """Return one action chunk per requested ID, defaulting to all buffered IDs."""
        from robosandbox_api import hold_action

        ids = list(self.obs_buffer) if env_ids is None else env_ids
        return [
            [hold_action(self.obs_buffer[idx], self.action_spec) for _ in range(self.action_horizon)]
            for idx in ids
        ]
