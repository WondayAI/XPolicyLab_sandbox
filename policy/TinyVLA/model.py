from XPolicyLab.utils.policy_io import policy_dimensions, pack_observation, unpack_action, policy_checkpoint, latest_numbered
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from XPolicyLab.policy_template import ModelPolicy


TINYVLA_DIR = Path(__file__).resolve().parent / "tinyvla"
if str(TINYVLA_DIR) not in sys.path:
    sys.path.append(str(TINYVLA_DIR))

from eval_real_franka import llava_pythia_act_policy


class Model(ModelPolicy):
    max_num_envs = None

    def __init__(self, model_cfg):
        self.action_type = model_cfg["action_type"]
        self.camera_keys = list(model_cfg["camera_keys"])
        self.robot_action_dim_info = policy_dimensions(model_cfg)

        run = policy_checkpoint(model_cfg, __file__)
        self.policy = llava_pythia_act_policy({
            "model_path": str(latest_numbered(run, "checkpoint-*")),
            "model_base": str(run / "pretrained_vlm"),
            "enable_lora": model_cfg["enable_lora"],
            "conv_mode": model_cfg["conv_mode"],
        })
        self.policy.policy.eval()

        with open(run / "dataset_stats.pkl", "rb") as f:
            self.stats = pickle.load(f)

        self.latest_obs = {}
        self.latest_env_idx_list = []

    def update_obs(self, obs_list, env_ids=None):
        env_ids = list(range(len(obs_list))) if env_ids is None else list(env_ids)
        self.latest_env_idx_list = []
        for env_idx, obs in zip(env_ids, obs_list, strict=True):
            self.latest_obs[env_idx] = self._encode_obs(obs)
            self.latest_env_idx_list.append(env_idx)

    def get_action(self, env_ids=None):
        if env_ids is None:
            env_ids = self.latest_env_idx_list
        action_dict_list = []
        for env_idx in env_ids:
            env_idx = int(env_idx)
            curr_image, robot_state, raw_lang = self.latest_obs[env_idx]

            batch = self.policy.process_batch_to_llava(curr_image, robot_state, raw_lang)
            with torch.inference_mode():
                all_actions = self.policy.policy(**batch, eval=True)

            action_chunk = all_actions[0].detach().cpu().to(torch.float32).numpy()
            action_chunk = (
                action_chunk * self.stats["action_std"] + self.stats["action_mean"]
            )

            action_dict_list.append(
                unpack_action(
                    action_chunk,
                    action_type=self.action_type,
                    robot_action_dim_info=self.robot_action_dim_info,
                )
            )
        return action_dict_list

    def reset(self):
        self.latest_obs.clear()
        self.latest_env_idx_list.clear()

    def _encode_obs(self, obs):
        cam_chws = []
        for cam_key in self.camera_keys:
            rgb = self._load_camera_rgb(obs["vision"][cam_key])
            cam_chws.append(np.transpose(rgb, (2, 0, 1)))

        stacked = np.stack(cam_chws, axis=0).astype(np.float32) / 255.0
        curr_image = torch.from_numpy(stacked).cuda().unsqueeze(0)

        state_vec = pack_observation(
            obs=obs,
            action_type=self.action_type,
            robot_action_dim_info=self.robot_action_dim_info,
        ).astype(np.float32)
        state_vec = (state_vec - self.stats["qpos_mean"]) / self.stats["qpos_std"]
        robot_state = torch.from_numpy(state_vec).cuda().unsqueeze(0)

        raw = obs.get("instruction") or obs["instructions"]
        if isinstance(raw, (list, tuple, np.ndarray)):
            raw = raw[0]
        if isinstance(raw, (bytes, bytearray, np.bytes_)):
            raw = raw.decode("utf-8")
        raw_lang = str(raw)

        return curr_image, robot_state, raw_lang

    def _load_camera_rgb(self, camera_obs):
        raw = camera_obs.get("color") if "color" in camera_obs else camera_obs.get("colors")
        if raw is None:
            raise KeyError("camera observation must contain 'color' or 'colors'")

        rgb = np.asarray(raw)
        return cv2.resize(rgb, (640, 480), interpolation=cv2.INTER_AREA)
