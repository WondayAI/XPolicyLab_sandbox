"""Reference policy that holds every active robot's current pose."""

from XPolicyLab.policy_template import ModelPolicy
from XPolicyLab.utils.process_data import get_robot_action_dim_info


class Model(ModelPolicy):
    # Use 1 for a policy that only supports a single environment.
    max_num_envs = None
    deployment_keys = frozenset({"policy_name", "ckpt_name", "action_horizon"})

    def __init__(self, model_cfg):
        super().__init__()
        from robosandbox_api import action_dim

        self.model_cfg = model_cfg
        self.env_cfg_type = model_cfg["env_cfg_type"]
        self.batch_size = model_cfg["num_envs"]
        self.action_spec = model_cfg["action_spec"]
        self.state_spec = model_cfg.get("state_spec") or {}
        self.action_horizon = model_cfg.get("action_horizon", 2)
        if type(self.action_horizon) is not int or self.action_horizon < 1:
            raise ValueError("action_horizon must be a positive integer")

        self.robot_action_dim_info = get_robot_action_dim_info(
            model_cfg["robot_description"], action_spec=self.action_spec,
            state_spec=model_cfg.get("state_spec"),
        )
        self._default_action_dim = action_dim(self.action_spec)
        self.action_dim = self._default_action_dim
        self.obs_buffer = {}

    def reset(self):
        self.obs_buffer.clear()
        self.action_dim = self._default_action_dim

    def close(self):
        self.obs_buffer.clear()

    def update_obs(self, obs_list, env_ids=None):
        """Keep the latest frame for each active slot, keyed by its original ID."""
        ids = range(len(obs_list)) if env_ids is None else env_ids
        self.obs_buffer = dict(zip(ids, obs_list, strict=True))

    def _hold(self, observation):
        from robosandbox_api import hold_action

        spec = self.action_spec
        if self.model_cfg["bench_name"] == "RoboTwin":
            # The native planner consumes one field for both arms. If either
            # joint reading is absent, both arms need a pose for this step.
            arms = ("left_arm", "right_arm")
            state = observation["state"]
            if any(state.get(arm, {}).get("joint_state") is None for arm in arms):
                if not all("ee_pose" in spec[arm] for arm in arms):
                    raise ValueError("RoboTwin requires a common target field for both arms")
                spec = {**spec, **{arm: {"ee_pose": spec[arm]["ee_pose"]} for arm in arms}}
        action = hold_action(observation, spec)
        # A pose hold copies readings by position. Reject mismatches only on
        # absolute joint targets that are actually used.
        for part, fields in action.items():
            if "joint_state" not in fields:
                continue
            target = (spec.get(part) or {}).get("joint_state") or {}
            names = ((self.state_spec.get(part) or {}).get("joint_state") or {}).get("names")
            if (target.get("mode", "absolute") == "absolute" and names and target.get("names")
                    and list(names) != list(target["names"])):
                raise ValueError(f"Inconsistent state and action joint order for {part}")
        return action

    def get_action(self, env_ids=None):
        """Return one action chunk per requested ID, defaulting to all buffered IDs."""
        from robosandbox_api import flatten_action

        ids = list(self.obs_buffer) if env_ids is None else env_ids
        chunks = [
            [self._hold(self.obs_buffer[idx]) for _ in range(self.action_horizon)]
            for idx in ids
        ]
        # A hold can fall back to a pose when joint readings are unavailable.
        # Different slots can therefore have different flat widths.
        if chunks:
            widths = {flatten_action(chunk[0], self.action_spec).size for chunk in chunks}
            self.action_dim = widths.pop() if len(widths) == 1 else None
        return chunks
