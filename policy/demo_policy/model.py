"""Reference policy that holds every active robot's current pose."""

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.process_data import get_robot_action_dim_info


class Model(ModelTemplate):
    # Use 1 for a policy that only supports a single environment.
    max_num_envs = None

    def __init__(self, model_cfg):
        super().__init__()
        from robosandbox_api import action_dim

        self.model_cfg = model_cfg
        self.action_type = model_cfg["action_type"]
        self.action_spec = model_cfg["action_spec"]
        self.action_horizon = model_cfg.get("action_horizon", 2)
        if type(self.action_horizon) is not int or self.action_horizon < 1:
            raise ValueError("action_horizon must be a positive integer")

        self.robot_action_dim_info = get_robot_action_dim_info(
            model_cfg["robot_description"], action_spec=self.action_spec,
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
