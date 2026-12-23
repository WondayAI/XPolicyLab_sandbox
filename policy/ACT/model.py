from XPolicyLab.utils.policy_io import policy_dimensions, pack_observation, unpack_action, policy_checkpoint
import cv2
import numpy as np
import torch
from .detr.act_policy import ACT
from argparse import Namespace

from XPolicyLab.policy_template import ModelPolicy
import os

class Model(ModelPolicy):
    max_num_envs = 1

    def __init__(self, model_cfg):
        self.camera_names = model_cfg.get('camera_names', [])
        model_cfg['camera_names'] = self.camera_names

        self.robot_action_dim_info = policy_dimensions(model_cfg)
        self.action_type = model_cfg["action_type"]
        from XPolicyLab.utils.process_data import get_robot_state_schema
        model_cfg["action_dim"] = sum(get_robot_state_schema(self.action_type, self.robot_action_dim_info).values())
        os.environ["ACT_ACTION_DIM"] = str(model_cfg["action_dim"])
        if not model_cfg.get("ckpt_dir"):
            model_cfg["ckpt_dir"] = str(policy_checkpoint(model_cfg, __file__))
        self.model = ACT(model_cfg, Namespace(**model_cfg))

    def update_obs(self, obs_list, env_ids=None):
        obs, = obs_list
        encoded_obs = self.encode_obs(obs, self.action_type, self.robot_action_dim_info)
        self.model.update_obs(encoded_obs)

    def get_action(self, env_ids=None):
        actions = self.model.get_action()
        action_list = unpack_action(actions, self.action_type, self.robot_action_dim_info)
        return [action_list]

    def reset(self):
        # Reset temporal aggregation state if enabled
        if self.model.temporal_agg:
            self.model.all_time_actions = torch.zeros([
                self.model.max_timesteps,
                self.model.max_timesteps + self.model.num_queries,
                self.model.state_dim,
            ]).to(self.model.device)
            self.model.t = 0
        else:
            self.model.t = 0

    def encode_obs(self, observation, action_type, robot_action_dim_info):
        res_dict = dict()

        for camera_name in self.camera_names:
            if camera_name not in observation["vision"]:
                raise ValueError(f"Expected camera '{camera_name}' not found in observation['vision']")
            color = cv2.resize(observation["vision"][camera_name]["color"], (640, 480), interpolation=cv2.INTER_LINEAR)
            color = np.moveaxis(color, -1, 0) / 255.0
            res_dict[camera_name] = color

        res_dict["qpos"] = pack_observation(observation, action_type, robot_action_dim_info)

        return res_dict
