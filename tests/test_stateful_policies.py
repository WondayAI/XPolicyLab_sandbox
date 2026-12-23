"""Local history and replanning checks with no model checkpoints."""
import os
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from XPolicyLab.policy.G05 import Policy as G05
from XPolicyLab.policy.GO_3_Nano_preview import Policy as GO3
from XPolicyLab.policy.OpenDM import Policy as OpenDM
from XPolicyLab.policy.VPP2 import Policy as VPP2
from XPolicyLab.policy.WallX import Policy as WallX
from XPolicyLab.utils.policy_io import unpack_action

DIMS = {'arm_dim': [6, 6], 'ee_dim': [1, 1]}


def observation(step):
    image = np.full((16, 16, 3), step, np.uint8)
    return dict(vision={name: {'color': image} for name in ('cam_head', 'cam_left_wrist', 'cam_right_wrist')},
                instruction='stack bowls', state=unpack_action(np.full(14, step), 'joint', DIMS))


class HistoryTests(unittest.TestCase):
    def test_opendm_replans_at_shortest_prefix_and_resets_history(self):
        model = OpenDM.__new__(OpenDM)
        model._observations, model._history_by_env, model._history_sequence_by_env = {}, {}, {}
        model.history_image_key = 'images_1'
        model.history_action_interval = 2
        model._history_buffer_maxlen = 3
        model.history_slots = 2
        model._predict = lambda i, obs: [i] * (1 if i == 7 else 3)
        model.update_obs([observation(0), observation(9)], [3, 7])
        self.assertEqual(model.get_action([7, 3]), [[7], [3]])
        for step in [1, 2]:
            model.update_obs([observation(step)], [3])
        self.assertEqual(model.get_action(), [[3, 3, 3]])
        self.assertEqual(model._history_sequence_by_env, {3: 3, 7: 1})
        self.assertEqual(np.asarray(model._history_images_for(3)[-1])[0, 0, 0], 0)
        model.reset()
        self.assertFalse(model._history_by_env)

    @patch.dict(os.environ, ROBODOJO_G05_OBS_OFFSETS='[-4,-2,0]')
    def test_g05_offsets_use_frames_including_mid_chunk_observations(self):
        model = G05.__new__(G05)
        model.obs_processor = SimpleNamespace(num_obs_steps=3)
        model.processor = object()
        model._build_obs_dict = lambda raw, processor: {'images': {'cam': torch.empty(0, dtype=torch.uint8)},
                                                       'state': {'q': torch.empty(0)}}
        model._to_g05_raw_obs = lambda step: {'images': {'cam': [step]}, 'state': {'q': [step]}}
        model.reset()
        for frame in range(6):
            model.update_obs([frame, frame + 10], [7, 3])
            if frame == 1:
                data = model._prepare_history(model.history[7])
                self.assertEqual(data['images']['cam'].flatten().tolist(), [0, 0, 1])
        data = model._prepare_history(model.history[3])
        self.assertEqual(data['state']['q'].flatten().tolist(), [11, 13, 15])
        model.reset()
        self.assertFalse(model.history)

    def test_wallx_records_every_frame_and_keeps_memory_per_slot(self):
        model = WallX.__new__(WallX)
        model.policy = Mock()
        model.model_cfg = {'capacity': 22, 'task_name': 'stack_bowls'}
        model.horizon, model.replan_steps = 4, 2
        model.policy.reset.return_value = dict(version=1, prev_sim_frame=None, mem_frame_ids=[])
        requests = []

        def infer(rows):
            requests.extend(rows)
            action = {f'{side}_ee_{key}': np.zeros(size) for side in ('left', 'right')
                      for key, size in [('pose', 7), ('joint_state', 1)]}
            return [dict(actions=[action] * 4, kfmem_state=dict(
                version=1, prev_sim_frame=row['sim_frame'], mem_frame_ids=[], last_sel_frame=0,
                consec_skip=0, dump_count=0)) for row in rows]

        model.policy.infer_batch.side_effect = infer
        model.reset()
        model.update_obs([observation(0), observation(3)], [8, 2])
        self.assertEqual([len(chunk) for chunk in model.get_action([2, 8])], [2, 2])
        for step in [1, 2]:
            model.update_obs([observation(step)], [8])
        self.assertIn('ee_pose', model.get_action()[0][0]['left_arm'])
        self.assertEqual([row['sim_frame'] for row in requests[-1]['kfmem_history']], [1, 2])
        self.assertEqual(model.memory[2].prev_sim_frame, 0)
        model.reset()
        self.assertFalse(model.memory)

    def test_simate_history_masks_early_slots_and_resets(self):
        path = Path(__file__).resolve().parents[1] / 'policy/Simate_beta/history.py'
        history = runpy.run_path(str(path))['CameraHistory'](2, 2)
        for i in range(5):
            history.update(np.array([i]), 3)
        history.update(np.array([8]), 7)
        self.assertEqual([int(frame[0]) for frame in history.frames_for(3)], [0, 2])
        self.assertEqual(history.frames_for(7), [None, None])
        history.reset()
        self.assertEqual(history.frames_for(3), [None, None])

    def test_vpp2_records_once_and_returns_single_pose_chunk(self):
        model = VPP2.__new__(VPP2)
        model.model = Mock()
        model.action_type, model.pose_dim_info = 'ee', DIMS
        model.replan_steps, model.default_instruction = 2, 'task'
        model.model._infer_action_chunk.return_value = np.zeros((4, 16))
        obs = observation(0)
        obs['state'] = unpack_action(np.arange(16), 'ee', DIMS)
        model.reset()
        model.update_obs([obs], [0])
        self.assertEqual(model.model.observe.call_count, 1)
        chunks = model.get_action([0])
        self.assertEqual([len(chunk) for chunk in chunks], [2])
        self.assertEqual(len(chunks[0][0]['right_arm']['ee_pose']), 7)
        model.reset()
        self.assertIsNone(model.last_obs)

    def test_go3_reorders_stateless_requests_and_rejects_missing_cameras(self):
        model = GO3.__new__(GO3)
        model.keys = ('left_arm_joint_state', 'left_ee_joint_state', 'right_arm_joint_state', 'right_ee_joint_state')
        model.widths = (6, 1, 6, 1)
        model.steps, model.horizon = 5, 3
        model.config = {'image_size': [16, 16]}
        model.camera_keys = tuple(observation(0)['vision'])
        model._infer = lambda data: [{'left_arm_joint_state': data['state'][:6]}]
        model.update_obs([observation(2), observation(8)], [2, 8])
        self.assertEqual(model.get_action([8])[0][0]['left_arm']['joint_state'][0], 8)
        with self.assertRaises(KeyError):
            model.update_obs([{**observation(0), 'vision': {}}], [2])
