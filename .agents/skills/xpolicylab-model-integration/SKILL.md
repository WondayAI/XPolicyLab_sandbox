---
name: xpolicylab-model-integration
description: Integrate a robot policy into XPolicyLab as a policy/<POLICY>/ adapter. Use when adding or updating a policy adapter, implementing model.py or deploy.yml, wiring install/process_data/train/eval scripts, or debugging debug-mode evaluation in the XPolicyLab repo.
---

# XPolicyLab Model Integration

Add each policy as a self-contained `policy/<POLICY>/` adapter. Keep upstream model code unchanged where possible. Choose the reference that matches the evaluation path.

## Before starting

Confirm with the user, or state the assumption explicitly in your first reply:

- Where the upstream model code and checkpoints live (repo URL, local path, or "not available yet").
- Which `env_cfg_type` (robot) and `action_type` (`joint` / `ee`) the model supports.
- Whether this is a full integration or eval-only (no `process_data.sh` / `train.sh`).
- Which conda/uv environment to use for the policy side.

## Choose the evaluation path

For a new RoboSandbox adapter or a requested migration, use the [migration guide](../../../evaluation/MIGRATION.md) and [demo_policy](../../../policy/demo_policy/README.md).

1. Keep `deploy.yml` model-only and get runtime settings from the session. Use `get_robot_action_dim_info` with the robot description and session specs for arm and hand widths. Use `action_dim(action_spec)` for the default width and `len(flatten_action(action, action_spec))` for the predicted fields.
2. Define the complete loop directly in [deploy.py](../../../policy/demo_policy/deploy.py) with one entry point, `eval_one_episode(env_manager, policy_manager)`. Use `eval.sh` to start the examiner and policy runner. The examiner owns environment reset and scoring.
3. Keep lists even for one slot. Call `policy_manager.update_obs(observations, env_ids)` every step. It adds `env_idx` to each observation for `Model.update_obs(obs_list)`. Store history by this ID. Implement `get_action(env_ids)` on the model and call it through `policy_manager.get_action(env_ids)`. Return one sequence of nested actions per requested ID in order, matching `model_cfg["action_spec"]`.
4. Declare `max_num_envs` and clear per-slot history in `reset()`. Run the target adapter's debug checks with raw and JPEG frames. Use `EVAL_EPISODES=2` to verify model reuse across rounds and test that finishing one slot preserves all other slot IDs.

For an existing WebSocket adapter, follow the workflow below. Keep the shared RGB, data conversion, checkpoint and documentation conventions for both paths.

## Existing WebSocket workflow

1. Read the adapter and its upstream model's inference API, dependencies and checkpoint layout.
2. Use `policy/AHA_WAM/` as a WebSocket reference. The scaffold script copies the RoboSandbox demo.
3. Implement `model.py` first (contract below). The policy server imports `XPolicyLab.policy.<POLICY>.model`, so keep the directory importable (`__init__.py`). Put environment setup in `install.sh`; add `process_data.sh` / `train.sh` only if the model supports them. If the policy trains on LeRobot data, default to the official converters — `scripts/transform_lerobot_v21_format.py` / `scripts/transform_lerobot_v30_format.py`, or a prepared export produced by them — and let `process_data.sh` only link and normalize the dataset; write a custom converter only when the model needs a layout the official keys cannot express, and document that deviation.
4. Retain the WebSocket `eval_one_episode*` exports and the full [WebSocket configuration](../../../CONTRIBUTING.md#deployyml), including `policy_name`, `protocol: ws`, `host`, `port` and the fields the setup scripts override.
5. Debug without a simulator, from `policy/<POLICY>/`:

   ```bash
   export EVAL_ENV_TYPE=debug
   bash eval.sh RoboDojo stack_bowls <ckpt_name> arx_x5 joint 0 0 0 <policy_env> base
   ```

   `<policy_env>` (arg 9) follows the adapter's own convention — a conda env name, `uv`, or an environment path; `policy/Pi_05`, for example, requires `uv` (see its README). The trailing `base` is the eval-env conda env (arg 10).

   Fix import, server-startup, action-key, and shape errors until the loop completes. Run once more with `DEBUG_OBS_ENCODED=1` so the debug client sends encoded camera colors and the server-side decode path is exercised.
6. Static checks from the repo root: `bash -n policy/<POLICY>/*.sh` and `python -m py_compile policy/<POLICY>/model.py policy/<POLICY>/deploy.py`.
7. Write `policy/<POLICY>/README.md`: install, data, train, and eval commands, supported `action_type` / `env_cfg_type`, checkpoint layout, known limitations. An adapter that trains on LeRobot data must also declare, under `Data Processing`, the dataset version and whether its keys match the official converters (README, [Official LeRobot conversion](../../../README.md#official-lerobot-conversion)) — naming the converter or prepared export when they do, and the deviation when they do not.

## WebSocket model contract (`model.py`)

Define `class Model(ModelTemplate)`, importing `ModelTemplate` from `XPolicyLab.model_template`:

| Method | Contract |
| --- | --- |
| `__init__(model_cfg)` | `model_cfg` is `deploy.yml` merged with CLI overrides (`ckpt_name`, `action_type`, `env_cfg_type`, `seed`, `gpu_id`, ...). Load checkpoints and processors here. |
| `update_obs(obs)` / `update_obs_batch(obs_list)` | Store observation dict(s) for the next action call. |
| `get_action()` | Return one action chunk: `list[dict]` of numpy arrays. |
| `get_action_batch(env_idx_list=None)` | Batched chunks aligned with active env indices; fall back to the config batch size when `None`. |
| `reset()` | Clear model state between episodes. |

Action dict keys: dual-arm uses `left_arm_joint_state` / `right_arm_joint_state` plus `left_ee_joint_state` / `right_ee_joint_state`; single-arm drops the `left_` / `right_` prefix; `action_type=ee` replaces `*_arm_joint_state` with `*_ee_pose` as `[x, y, z, qw, qx, qy, qz]`.

Take dimensions from `get_robot_action_dim_info(env_cfg_type)` in `XPolicyLab.utils.process_data`, and register every new robot in **both** robot-info files — `AGENTS.md` at the repo root has the table and explains why the two `get_action_dim` entry points read different files. A private loader is acceptable only when it must run without importing XPolicyLab, and then it needs a configurable root plus a fallback, as `policy/AHA_WAM` does with `env_cfg_root`.

## Conventions

`AGENTS.md` at the repo root states the image, path, and dimension rules that apply to every change; it is always loaded, so follow it rather than re-deriving anything. The three that adapters get wrong most often: `model.py` never decodes (the server already did); offline code decodes **only** via `decode_image_bit` and writes stored bits **only** via `encode_image_bit`, because image bits come in two byte formats plus older container layouts and only that pair covers them all (see README [Standard Data Formats](../../../README.md#decode-only-through-decode_image_bit)); and everything is RGB end to end — a `COLOR_BGR2RGB` added after a decode is always a bug, since the decoded pixels are indistinguishable to the eye — only the buffer's marker tells the formats apart — and a caller-side swap is right on at most one of them. The only exceptions are medium adapters around `cv2.VideoWriter` / `cv2.VideoCapture` and a documented `deploy.yml` opt-in like `policy/Dexora_1B`'s `input_color_order`.

Adapter-specific conventions on top of those:

- RoboSandbox `eval.sh` accepts `bench_name task_name ckpt_name env_cfg_type seed policy_gpu_id env_gpu_id policy_env eval_env`. Use `current` or Conda environment names. Existing WebSocket adapters keep their extra `action_type` argument before the seed.
- **The importable root is `Path(__file__).resolve().parent.parents[2]`** (equivalently `Path(__file__).resolve().parents[3]`) — the parent of the XPolicyLab checkout, since the server imports `XPolicyLab.policy.<POLICY>.model`. Counted from the policy directory, `parents[3]` is especially damaging: it silently shadows modules when inserted at `sys.path[0]`.
- **Resolve checkpoints with `XPolicyLab.utils.checkpoint_resolver`**: `resolve_checkpoint_root(model_cfg, checkpoints_dir)` covers the shared precedence (explicit `deploy.yml` path key, `ckpt_name` as a path, the concatenated run-dir name, then `checkpoints/<ckpt_name>`). Adapters with an extra naming layer build on `build_run_dir_name` / `candidate_checkpoint_roots` instead of starting over. Checkpoints land in `checkpoints/<bench_name>-<ckpt_name>-<env_cfg_type>-<action_type>-<seed>/`.
- Observations carry the language prompt under `instruction` (string; fall back to `instructions`). Poses are `[x, y, z, qw, qx, qy, qz]`.
- Trajectory HDF5 files store a singular `instruction` string and camera extrinsics as `extrinsic_matrix`. WebSocket observations use `extrinsics_matrix`. RoboSandbox uses `extrinsics` when calibration is visible.
- The repo README's "Standard Data Formats" section covers WebSocket observations and offline trajectories. For RoboSandbox, read the session specs.

## WebSocket debug-mode troubleshooting

| Symptom | Usual cause |
| --- | --- |
| `ModuleNotFoundError` for the policy | Missing `policy/<POLICY>/__init__.py`, or `install.sh` did not install into the env passed as `<policy_env>`. |
| Client retries connect, then gives up | The server crashed during model loading — read the policy-server log, not the client log; model tracebacks are only printed server-side. |
| Action rejected for wrong keys/dims | Action dict keys must match `action_type` and the arm count; take dims from `get_robot_action_dim_info(env_cfg_type)`. |
| `FileNotFoundError` on `env_cfg/<type>.yml` or `_robot_info.json` | The adapter built the `env_cfg` path itself and pointed it inside the repo, or the robot is registered in only one of the two robot-info files. |
| Works plain, fails with `DEBUG_OBS_ENCODED=1` | `model.py` is decoding images itself, or assumes writable arrays — decoded arrays are read-only views, so copy first. |
| Call times out | Inference is slower than `request_timeout_s` (default 120 s); raise it in `deploy.yml`. |

## Reporting back

Finish with: what was created or changed, the exact eval command you ran and its result, supported `action_type` / `env_cfg_type`, expected checkpoint layout, and anything still unverified (e.g. training untested, no real checkpoint available). Never claim the debug loop passed if you could not run it.
