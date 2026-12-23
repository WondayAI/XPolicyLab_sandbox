"""Exercise MR0's per-step teacher memory without loading neural weights."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np
from robosandbox_api import SandboxError

from XPolicyLab.policy.Meituan_Robotics_0 import Policy, deploy
from XPolicyLab.utils.policy_io import unpack_action

SOURCE = Path(__file__).resolve().parents[1] / 'policy/Meituan_Robotics_0/source_starvla'
DIMS = {'arm_dim': [6, 6], 'ee_dim': [1, 1]}


class Environment:
    bench_name = 'RoboDojo'
    action_spec = {part: {'joint_state': {'shape': [width]}} for part, width in
                   [('left_arm', 6), ('left_ee', 1), ('right_arm', 6), ('right_ee', 1)]}

    def __init__(self):
        self.step_counts = [0, 0]
        self.ends = [3, 33]

    def case_metadata(self):
        return {}

    @property
    def active_env_ids(self):
        return [i for i in (0, 1) if self.step_counts[i] < self.ends[i]]

    @property
    def is_done(self):
        return self.step_counts == self.ends

    def get_obs(self, env_ids):
        observations = []
        for i in env_ids:
            image = np.full((480, 640, 3), self.step_counts[i], dtype=np.uint8)
            obs = dict(state=unpack_action(np.zeros(14), 'joint', DIMS), instruction=str(i),
                       vision={c: {'color': image} for c in ('cam_head', 'cam_left_wrist', 'cam_right_wrist')})
            observations.append(obs)
        return dict(observations=observations, step_counts=[self.step_counts[i] for i in env_ids],
                    dones=[False] * len(env_ids))

    def take_action(self, actions, env_ids):
        for i, action in zip(env_ids, actions, strict=True):
            assert action['left_arm']['joint_state'][0] == i
            self.step_counts[i] += 1
        return {'executed': [i in env_ids for i in (0, 1)]}


class HistoryDeploymentTests(unittest.TestCase):
    def setUp(self):
        source_path = patch.object(sys, 'path', [str(SOURCE), *sys.path])
        source_path.start()
        self.addCleanup(source_path.stop)
        resize = patch("starVLA.memory_inputs.prepare_history_images", side_effect=lambda images, *args: images)
        resize.start()
        self.addCleanup(resize.stop)
        self.env = Environment()
        self.policy = Policy.__new__(Policy)
        self.policy.data_config = {'visual_history': {'enabled': True, 'sample_fps': 0}}
        self.policy.action_type = 'joint'
        self.policy.action_dim = 14
        self.policy.robot_action_dim_info = DIMS
        self.policy.state_stats = dict(q01=np.zeros(14), q99=np.ones(14))
        self.policy.execute_horizon = 16
        self.policy.teacher = Mock()
        self.policy.teacher.encode.side_effect = lambda pairs: np.zeros((len(pairs), 32), np.float32)
        self.requests = []
        self.policy._predict_examples = self.predict

    def predict(self, examples):
        chunks = []
        for example in examples:
            index = int(example['lang'])
            frame = example['image_metas'][-1]['frame_idx']
            self.requests.append((index, frame))
            self.assertEqual(len(example['lam_memory']['features']), frame // 25)
            chunks.append(unpack_action(np.full((16, 14), index, float), 'joint', DIMS))
        return chunks

    def test_partial_batch_completion_and_dense_history(self):
        deploy.eval_one_episode(self.env, self.policy)
        self.assertEqual(self.env.step_counts, self.env.ends)
        self.assertEqual(self.requests, [(0, 0), (1, 0), (1, 16), (1, 32)])
        self.assertEqual([len(call.args[0]) for call in self.policy.teacher.encode.call_args_list], [13, 16])
        self.policy.reset()
        self.assertFalse(self.policy.memory_by_env)

    def test_invalid_last_action_rejected_before_first_step(self):
        def invalid(examples):
            chunks = self.predict(examples)
            chunks[-1][-1]['left_arm']['joint_state'][0] = np.nan
            return chunks

        self.policy._predict_examples = invalid
        with self.assertRaises(SandboxError):
            deploy.eval_one_episode(self.env, self.policy)
        self.assertEqual(self.env.step_counts, [0, 0])
