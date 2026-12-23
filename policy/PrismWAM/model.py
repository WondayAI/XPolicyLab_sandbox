"""Keep the XPolicyLab registration boundary separate from model inference."""

from XPolicyLab.utils.policy_io import policy_dimensions
from pathlib import Path

from XPolicyLab.policy_template import ModelPolicy
from XPolicyLab.utils.checkpoint_resolver import (
    DEFAULT_EXPLICIT_KEYS,
    resolve_checkpoint_root,
)

from prismwam.integrations.xpolicylab import PrismWAMAdapter


class Model(ModelPolicy):
    max_num_envs = None

    def __init__(self, model_cfg):
        super().__init__()
        args = dict(model_cfg)
        args["recipe"] = model_cfg["bench_name"].lower()
        policy_dir = Path(__file__).resolve().parent
        args["policy_dir"] = str(policy_dir)
        args["model_path"] = str(
            resolve_checkpoint_root(
                args,
                policy_dir / "checkpoints",
                policy_dir=policy_dir,
                explicit_keys=("model_path", *DEFAULT_EXPLICIT_KEYS),
            )
        )
        self.model = PrismWAMAdapter(args, robot_info=policy_dimensions(model_cfg))

    def update_obs(self, obs_list, env_ids=None):
        env_ids = list(range(len(obs_list))) if env_ids is None else list(env_ids)
        self.model.update_obs(obs_list, env_ids)

    def get_action(self, env_ids=None):
        return self.model.get_action(env_ids)

    def reset(self):
        return self.model.reset()

    def prepare_case(self, *args, **kwargs):
        return self.model.prepare_case(*args, **kwargs)
