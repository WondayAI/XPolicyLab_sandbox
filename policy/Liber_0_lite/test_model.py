"""CPU contract tests; the neural inference engine is explicitly mocked."""
import importlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

adapter = importlib.import_module("XPolicyLab.policy.Liber_0_lite.model")
from XPolicyLab.utils.process_data import decode_obs_images, encode_image_bit
from XPolicyLab.utils.policy_io import pack_observation, unpack_action


@pytest.mark.parametrize("policy_name", ["Liber_0_lite", "Liber_0_preview"])
def test_deployment_options_are_documented(policy_name):
    directory = Path(__file__).resolve().parent.parent / policy_name
    config = yaml.safe_load((directory / "deploy.yml").read_text())
    readme = (directory / "README.md").read_text()
    standard = {"policy_name", "ckpt_name", "action_type", "checkpoint_seed"}
    for key in config.keys() - standard:
        default = "null" if config[key] is None else str(config[key])
        assert f"| `{key}` | `{default}` |" in readme


class Engine:
    action_horizon = 32
    robotwin_camera_layout = "four_grid_288x384"
    model = SimpleNamespace(dit=SimpleNamespace(action_dim=14), action_expert_stability_fp32=True)

    def __init__(self):
        self.calls = []
        self.batch_calls = []
        self.actions = np.tile(np.arange(14, dtype=np.float32), (32, 1))

    def infer_action_chunk(self, observation, instruction, request_seed):
        self.calls.append((observation, instruction, request_seed))
        return self.actions.copy()

    def infer_action_batch(self, observations, instructions, request_seeds):
        self.batch_calls.append((observations, instructions, request_seeds))
        return np.stack([self.infer_action_chunk(obs, instruction, seed)
                         for obs, instruction, seed in zip(observations, instructions, request_seeds)])


@pytest.fixture
def policy(monkeypatch, tmp_path):
    config = yaml.safe_load((Path(__file__).parent / "deploy.yml").read_text())
    config.update(device="cpu", action_type="joint", env_cfg_type="arx_x5", inference_seed=0,
                  ckpt_name=str(tmp_path), bench_name="RoboDojo", task_name="unused")
    engine = Engine()
    monkeypatch.setattr(adapter, "_load_policy", lambda cfg, root: engine)
    monkeypatch.setattr(adapter, "policy_dimensions", lambda env: {"arm_dim": [6, 6], "ee_dim": [1, 1]})
    return adapter.Model(config)


def observation(value=10):
    return {
        "instruction": "Place the object in the box.",
        "vision": {name: {"color": np.full((24, 32, 3), value + i, dtype=np.uint8)}
                   for i, name in enumerate(("cam_head", "cam_left_wrist", "cam_right_wrist"))},
        "state": unpack_action(np.arange(14), "joint", {"arm_dim": [6, 6], "ee_dim": [1, 1]}),
    }


def test_cue_is_copied_and_fixed_until_reset(policy):
    first = observation(10)
    policy.update_obs([first])
    first["vision"]["cam_head"]["color"][:] = 80
    policy.update_obs([observation(30)])
    assert np.all(policy._batch[0]["observation"]["visual_cue_rgb"] == 10)
    assert np.all(policy._batch[0]["observation"]["head_camera_rgb"] == 30)
    policy.reset()
    policy.update_obs([observation(40)])
    assert np.all(policy._batch[0]["observation"]["visual_cue_rgb"] == 40)


def test_joint_order_horizon_and_seed_sequence(policy):
    obs = observation()
    obs.update(task_name="not used", layout_id=123, _external_request_seed=999)
    policy.update_obs([obs])
    actions, = policy.get_action()
    assert len(actions) == 16
    assert np.array_equal(policy._batch[0]["observation"]["joint_action_vector"], np.arange(14))
    for item in actions:
        assert np.array_equal(pack_observation({"state": item}, "joint", policy.robot_action_dim_info), np.arange(14))
    policy.get_action()
    assert [call[2] for call in policy.policy.calls] == [0, 1]
    policy.reset()
    policy.update_obs([observation()])
    policy.get_action()
    assert policy.policy.calls[-1][2] == 0


def test_readonly_rgb_observations_are_supported(policy):
    obs = observation()
    for view in obs["vision"].values():
        view["color"].flags.writeable = False
    policy.update_obs([obs])
    assert policy._batch[0]["cue"].flags.writeable
    assert len(policy.get_action()[0]) == 16


def test_server_decoded_encoded_rgb_has_no_extra_channel_swap(policy):
    obs = observation()
    colors = ((210, 20, 40), (20, 210, 40), (20, 40, 210))
    for i, (view, color) in enumerate(zip(obs["vision"].values(), colors)):
        image = np.full((24, 32, 3), color, dtype=np.uint8)
        encoded = encode_image_bit(image)
        view["color"] = np.asarray(bytearray(encoded), dtype=np.uint8) if i == 0 else encoded if i == 1 else image
    decoded = decode_obs_images(obs)
    policy.update_obs([decoded])
    for key, channel in (("head_camera_rgb", 0), ("left_camera_rgb", 1), ("right_camera_rgb", 2)):
        assert policy._batch[0]["observation"][key].mean(axis=(0, 1)).argmax() == channel
    assert np.array_equal(policy._batch[0]["cue"], decoded["vision"]["cam_head"]["color"])


def test_instruction_list_and_missing_instruction(policy):
    obs = observation()
    obs["instructions"] = [obs.pop("instruction")]
    policy.update_obs([obs])
    assert policy._batch[0]["instruction"] == "Place the object in the box."
    obs.pop("instructions")
    with pytest.raises(ValueError, match="instruction"):
        policy.update_obs([obs])


def test_no_actions_before_first_observation(policy):
    with pytest.raises(ValueError, match="update_obs"):
        policy.get_action()


@pytest.mark.parametrize("kind", ["shape", "nan"])
def test_invalid_predictions_surface(policy, kind):
    policy.update_obs([observation()])
    if kind == "shape":
        policy.policy.actions = np.zeros((31, 14), dtype=np.float32)
    else:
        policy.policy.actions[0, 0] = np.nan
    with pytest.raises(ValueError, match="Invalid predicted"):
        policy.get_action()


def test_batch_identity_cue_seed_subset_and_reset(policy):
    first, second = observation(10), observation(50)
    policy.update_obs([first, second], [7, 2])
    first['vision']['cam_head']['color'][:] = 99
    assert len(policy.get_action([2, 7])) == 2
    observations, _, seeds = policy.policy.batch_calls[-1]
    assert seeds == [0, 0]
    assert np.all(observations[0]['visual_cue_rgb'] == 50)
    assert np.all(observations[1]['visual_cue_rgb'] == 10)
    second['vision']['cam_head']['color'][:] = 80
    policy.update_obs([second], [2])
    assert len(policy.get_action()) == 1
    assert policy.policy.batch_calls[-1][2] == [1]
    assert policy._batch[7]['replan_index'] == 1
    policy.reset()
    policy.update_obs([second, first], [2, 7])
    policy.get_action()
    observations, _, seeds = policy.policy.batch_calls[-1]
    assert seeds == [0, 0]
    assert np.all(observations[0]['visual_cue_rgb'] == 80)
    assert np.all(observations[1]['visual_cue_rgb'] == 99)
    policy.reset()
    assert not policy._batch and not policy._batch_order


def test_batch_requires_unique_ids(policy):
    with pytest.raises(ValueError, match='unique'):
        policy.update_obs([observation(), observation()], [0, 0])
    with pytest.raises(ValueError, match='update_obs'):
        policy.get_action()
    policy.update_obs([observation()])
    with pytest.raises(KeyError):
        policy.get_action([1])


@pytest.mark.parametrize('kind', ['shape', 'nan'])
def test_invalid_batch_does_not_advance_counters(policy, kind):
    policy.update_obs([observation(), observation(20)], [2, 7])
    if kind == 'shape':
        policy.policy.actions = np.zeros((31, 14), dtype=np.float32)
    else:
        policy.policy.actions[0, 0] = np.nan
    with pytest.raises(ValueError, match='Invalid predicted batch'):
        policy.get_action()
    assert all(state['replan_index'] == 0 for state in policy._batch.values())


def test_loader_uses_bundled_runtime(monkeypatch, tmp_path):
    assets = tmp_path / 'assets'
    assets.mkdir()
    constructor = Mock(return_value=object())
    monkeypatch.setattr(adapter, 'Policy', constructor)
    config = dict(model_assets_path=str(assets), weights_file='model.pt',
                  device='cpu', num_inference_steps=10, seed=0)
    adapter._load_policy(config, tmp_path)
    constructor.assert_called_once_with(checkpoint_root=tmp_path, assets=assets,
        device='cpu', weights_file='model.pt', num_inference_steps=10)


@pytest.mark.parametrize("encoding", ["raw", "jpeg"])
def test_local_episode_with_mock_engine(policy, encoding):
    from XPolicyLab.evaluation import EnvManager, examiner
    from XPolicyLab.evaluation.model_loop import eval_one_episode
    from robosandbox_api.access import link_session

    slots = 1 if policy.max_num_envs == 1 else 2
    provider = examiner.make_environment(SimpleNamespace(mode="debug", benchmark="RoboDojo", depth=False))
    try:
        provider.create_session(tasks="align_blocks", env_cfg_type="arx_x5", num_envs=slots,
                                max_steps=18, image_encoding=encoding)
        provider.reset()
        with link_session(env=provider) as link:
            env = EnvManager(link)
            eval_one_episode(env, policy)
            assert env.step_counts == [18] * slots
    finally:
        provider.close()
    assert len(policy.policy.calls) == 2 * slots
    assert [call[2] for call in policy.policy.calls] == [0] * slots + [1] * slots
