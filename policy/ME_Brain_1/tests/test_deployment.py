"""Exercise per-step history and asynchronous termination without GPUs."""

from types import SimpleNamespace

import numpy as np

from XPolicyLab.policy.ME_Brain_1 import Policy, deploy
from XPolicyLab.policy.ME_Brain_1._source import configure_source
from XPolicyLab.utils.policy_io import unpack_action


class Environment:
    bench_name = "RoboDojo"
    action_spec = {part: {"joint_state": {"shape": [size]}} for part, size in (("arm", 1), ("ee", 1))}

    def __init__(self, limits):
        self.step_counts = [0] * (max(limits) + 1)
        self.limits = limits

    def case_metadata(self):
        return {}

    @property
    def active_env_ids(self):
        return [i for i, limit in self.limits.items() if self.step_counts[i] < limit]

    @property
    def is_done(self):
        return not self.active_env_ids

    def get_obs(self, env_ids):
        observations = []
        for i in env_ids:
            image = np.full((24, 24, 3), self.step_counts[i], np.uint8)
            observations.append(dict(
                instruction=str(i), state=unpack_action([i, 0], "joint", {"arm_dim": [1], "ee_dim": [1]}),
                vision={name: {"color": image} for name in ("cam_head", "cam_left_wrist", "cam_right_wrist")},
            ))
        return dict(observations=observations, step_counts=[self.step_counts[i] for i in env_ids],
                    dones=[False] * len(env_ids))

    def take_action(self, actions, env_ids):
        for i, action in zip(env_ids, actions, strict=True):
            assert action["arm"]["joint_state"][0] == i
            self.step_counts[i] += 1
        return {"executed": [True] * len(self.step_counts)}


def test_noncontiguous_ids_and_early_exit():
    configure_source()
    env = Environment({3: 5, 8: 33})
    model = Policy.__new__(Policy)
    model.action_type = "joint"
    model.robot_action_dim_info = {"arm_dim": [1], "ee_dim": [1]}
    model.task_name = "align_blocks"
    model.replan_steps = 16
    requests = []

    def infer(observation):
        requests.append((observation["prompt"], int(observation["hist_mask"].sum())))
        return {"actions": np.tile(observation["state"], (16, 1))}

    model.policy = SimpleNamespace(infer=infer)
    deploy.eval_one_episode(env, model)
    assert requests == [("3", 0), ("8", 0), ("8", 0), ("8", 1)]
    assert {i: buffer.next_step for i, buffer in model.history.items()} == env.limits
    model.reset()
    assert not model.history
