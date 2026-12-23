from XPolicyLab.utils.policy_io import unpack_action
import re

import numpy as np

from ..Liber_0_lite.model import Model as BaseModel, _required_path
from .generation import HighLevelEngine, HierarchyState
from .runtime import infer_action_chunk


class Model(BaseModel):
    max_num_envs = 1

    def __init__(self, model_cfg):
        super().__init__(model_cfg)
        self.engine = HighLevelEngine(
            _required_path(model_cfg, 'context_model_path'), device=model_cfg['device'],
            max_seq_len=1536, target_pixels=336 * 336,
            max_new_tokens=384, attn_implementation='flash_attention_2',
        )

    def reset(self):
        super().reset()
        self.observation = self.episode_cue = None
        self.replan_index = 0
        self.context = None
        self.locked = False

    def update_obs(self, obs_list, env_ids=None):
        obs, = obs_list
        self.observation, self.instruction = self._encode_observation(obs, self.episode_cue)
        self.episode_cue = self.observation["visual_cue_rgb"]

    def get_action(self, env_ids=None):
        if self.observation is None:
            raise RuntimeError('Call update_obs after reset before requesting actions.')
        if self.context is None:
            self.context = HierarchyState(l3=self.instruction)
        if self.context.l3 != self.instruction:
            raise ValueError('Instruction changed without reset.')
        observation = dict(self.observation)
        instruction = self.instruction
        bbox = None
        use_original = self.locked
        if not self.locked:
            images = [observation[key] for key in ('head_camera_rgb', 'left_camera_rgb', 'right_camera_rgb')]
            decision = self.engine.decide_batch([self.context], [images])[0]
            self.context.apply(decision, images[0])
            use_original = (
                re.sub(r'\s+', ' ', instruction.strip()).casefold().rstrip('.!?。！？ ')
                == re.sub(r'\s+', ' ', self.context.active_l2.strip()).casefold().rstrip('.!?。！？ ')
            )
            if self.replan_index == 0 and use_original:
                self.locked = True
        if not use_original:
            observation['visual_cue_rgb'] = self.context.cue_head_rgb.copy()
            bbox = self.context.cue_bbox
            instruction = f'{instruction.strip()}\nCurrent subtask instruction: {self.context.active_l2.strip()}'
        actions = np.asarray(infer_action_chunk(
            self.policy, observation, instruction, self.seed + self.replan_index, bbox,
        ), dtype=np.float32)
        if actions.shape != (self.policy.action_horizon, self.action_dim) or not np.isfinite(actions).all():
            raise ValueError(f'Invalid predicted action chunk: {actions.shape}')
        self.replan_index += 1
        return [unpack_action(actions[:self.replan_steps], self.action_type, self.robot_action_dim_info)]
