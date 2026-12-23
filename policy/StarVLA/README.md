# StarVLA

**Contributor:** RoboDojo Team | **Paper:** StarVLA: A Versatile Vision-Language-Action Model with Efficient Training and Policy Adaptation | **arXiv:** https://arxiv.org/abs/2604.05014 | **Original code:** https://github.com/starVLA/starVLA

`StarVLA` adapts the StarVLA vision-language-action framework to XPolicyLab/RoboDojo, exposing three variants that share the public `Qwen3-VL-4B-Instruct` backbone. Integration scripts live at this directory level; the vendored upstream implementation lives in `source_starvla/`.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Supported Variants

| Public name | StarVLA framework registry | Action head |
|---|---|---|
| `starVLA-OFT` | `QwenOFT` | MLP regression head over action-token hidden states |
| `starVLA-GR00T` | `QwenGR00T` | Flow-matching DiT action head |
| `starVLA-π` | `QwenPI_v3` | Layer-wise interleaved cross/self-attention DiT flow-matching head |

These names are reporting labels. All three variants use `StarVLA` as the XPolicyLab runtime `policy_name`; the selected checkpoint identifies the framework implementation. The action-policy components are trained from scratch, while Qwen3-VL-4B-Instruct is used as the public backbone initialization. No internal robot data, private demonstrations, hidden VLA pretraining, or unreleased pretrained policy weights are required by this adapter.

## External StarVLA Runtime Contract

The vendored `source_starvla` runtime implements the inference-side contract below. A separate checkout supplied through `starvla_root` must provide the same interface; checkpoints and normalization statistics are user-provided and are not included here.

- Register `QwenOFT`, `QwenGR00T`, and `QwenPI_v3` and reconstruct the framework selected by the checkpoint configuration.
- Accept three RGB observations (`cam_head`, `cam_left_wrist`, and `cam_right_wrist`), a language instruction, and an optional 14-dimensional ARX X5 absolute-joint state ordered as left arm, left gripper, right arm, and right gripper.
- Normalize state with the checkpoint's `arx_x5` training statistics before model inference. The 50-step RoboDojo schema uses q99 normalization for all dimensions, including the continuous grippers.
- Return normalized actions with shape `[batch, horizon, 14]` and expose `action_chunk_size` through websocket server metadata. The runtime must unnormalize actions with the matching `arx_x5` statistics before returning them to XPolicyLab.
- Support a 50-step predicted action chunk. RoboDojo executes the first 16 actions and then requests a new chunk.
- For the released RoboDojo PI-v3 checkpoint, route the layer-wise embeddings through the canonical interleaved DiT forward. The hand-written block loop predating StarVLA fix [`c521dec`](https://github.com/starVLA/starVLA/commit/c521decb7441c7dfea282c61dc758456bcffbb8f) silently treated every block as cross-attention and is incompatible with this checkpoint.

Released checkpoints should retain their run-directory layout so the runtime can find `config.yaml`, `config.full.yaml`, and `dataset_statistics.json` next to the `checkpoints/` directory. The public data-mixture name is `robodojo_arx_x5_h50_q99`; `robodojo_v21_all_h50_q99` remains supported as a compatibility alias.

## Installation

`install.sh` installs PyTorch 2.6, the upstream requirements, flash-attn, and `source_starvla/` in editable mode into the active environment:

```bash
cd XPolicyLab/policy/StarVLA
bash install.sh
conda activate <policy_env>  # e.g. starvla
```

## Data Processing

Converts RoboDojo demos into a LeRobot dataset at `data/<bench_name>-<ckpt_name>-<env_cfg_type>-<action_type>/`. `raw_task_dirs` is the source task dir (or comma-separated list) under `data/<bench_name>/` and defaults to `ckpt_name`; a non-numeric fifth argument is treated as `raw_task_dirs`. Use the same `ckpt_name` when launching `train.sh`, unless you also set `STARVLA_XPOLICY_DATASET_NAME` explicitly.

The output is LeRobot v3.0 with the official keys — `observation.state`, `action`, `observation.images.cam_high` / `cam_left_wrist` / `cam_right_wrist` ([official LeRobot conversion](../../README.md#official-lerobot-conversion)). The bundled converter is used instead of `scripts/transform_lerobot_v30_format.py` because starVLA's GR00T-style loader also needs a `meta/modality.json` written alongside the dataset.

```bash
cd XPolicyLab/policy/StarVLA
bash process_data.sh <bench_name> <ckpt_name> <env_cfg_type> <action_type> [expert_data_num] [raw_task_dirs]

# Example: convert stack_bowls demos for arx_x5 joint control
bash process_data.sh RoboDojo stack_bowls arx_x5 joint

# Example: create a 50-episode ablation while reading from the original task data
bash process_data.sh RoboDojo stack_bowls_50ep arx_x5 joint 50 stack_bowls

# Example: rename the output while using all episodes from the original task data
bash process_data.sh RoboDojo stack_bowls_full arx_x5 joint stack_bowls
```

## Training

```bash
cd XPolicyLab/policy/StarVLA
bash train.sh <bench_name> <ckpt_name> <env_cfg_type> <action_type> <seed> <gpu_id> [extra_args...]

# Example: train the converted stack_bowls dataset on GPU 0 (use gpu_id 0,1,2,3 for multi-GPU)
bash train.sh RoboDojo stack_bowls arx_x5 joint 0 0
```

Checkpoints land in `checkpoints/<bench_name>-<ckpt_name>-<env_cfg_type>-<action_type>-<seed>/`; at eval time `ckpt_name` may be the short run name, the full run-directory name, or a path to a checkpoint directory. The trainer generates a per-run config from `xpolicy_oft_vla.yaml` under `.generated/`, requires the converted LeRobot dataset (checked via `meta/modality.json`), and infers the process count from a comma-separated `gpu_id`; trailing `extra_args` are forwarded to the upstream trainer. Overrides: `STARVLA_DATA_ROOT` (default `data/`), `STARVLA_DATA_MIX` (default `xpolicylab_runtime`), `STARVLA_XPOLICY_DATASET_NAME` (default `<bench_name>-<ckpt_name>-<env_cfg_type>-<action_type>`).

## Evaluation

Use the [RoboSandbox runner](../../evaluation/MIGRATION.md). Set `action_type` and the training run’s `checkpoint_seed` in `deploy.yml`. The launch seed controls the environment. Use `EVAL_ENV_TYPE=debug` for a simulated input stream. Set `NUM_ENVS` to select the number of parallel slots.

```bash
cd XPolicyLab/policy/StarVLA
bash eval.sh <bench_name> <task_name> <ckpt_name> <env_cfg_type> <seed> \
  <policy_gpu_id> <env_gpu_id> <policy_conda_env> <eval_env_conda_env>

# Example: evaluate a trained stack_bowls checkpoint
bash eval.sh RoboDojo stack_bowls RoboDojo-stack_bowls-arx_x5-joint-0 arx_x5 0 0 0 <policy_conda_env> <eval_env_conda_env>
```



### Released Hugging Face RoboDojo checkpoints

Release-specific launchers, checkpoint preparation, simulator preflights, and
their reproducibility tests are kept together under `scripts/`.

Use the dedicated entry point for the released QwenOFT, QwenGR00T, and QwenPI_v3 checkpoints. It pins the exact Hugging Face revision, preserves the complete run-directory layout, verifies the weight and normalization SHA256 values, and loads the vendored model in the policy process:

```bash
# From a current RoboDojo checkout, install its official benchmark assets once.
cd RoboDojo
bash scripts/init_assets.sh
cd XPolicyLab/policy/StarVLA

# Exact seed-0 commands used for the 10-layout checks reported below.
NUM_ENVS=1 bash scripts/eval_hf_robodojo.sh oft build_tower 0 0 1 \
  <starvla_env> <robodojo_sim_env> 10
NUM_ENVS=5 bash scripts/eval_hf_robodojo.sh groot build_tower 0 0 1 \
  <starvla_env> <robodojo_sim_env> 10
NUM_ENVS=5 bash scripts/eval_hf_robodojo.sh pi_v3 build_tower 0 0 1 \
  <starvla_env> <robodojo_sim_env> 10

# Use `native` for the task's official episode count instead of a quick check.
bash scripts/eval_hf_robodojo.sh pi_v3 build_tower 0 0 1 <starvla_env> <robodojo_sim_env> native
```

The pinned releases' official 50-episode `build_tower` references are:

| Released checkpoint | Success rate | Score |
|---|---:|---:|
| [QwenOFT](https://huggingface.co/StarVLA/Qwen3vl4b-OFT-RoboDojo) | 36% | 50.60 |
| [QwenGR00T](https://huggingface.co/StarVLA/Qwen3vl4b-GR00T-RoboDojo) | 14% | 20.80 |
| [QwenPI_v3](https://huggingface.co/StarVLA/StarVLA-Qwen3vl4b-PIv3-RoboDojo) | 56% | 65.00 |

On 2026-08-09, we ran the three seed-0 commands above on RoboDojo `36bfcb7c` and XPolicyLab `fd420490` plus this change. The downloaded checkpoint and sidecar files matched every SHA256 pinned in the release manifest. The complete 10-layout results were:

| Released checkpoint | Isaac environments | Successes | Score | Unstable |
|---|---:|---:|---:|---:|
| QwenOFT | 1 | 4/10 | 58.00 | 0 |
| QwenGR00T | 5 | 1/10 | 20.00 | 0 |
| QwenPI_v3 | 5 | 5/10 | 57.00 | 0 |

With the same pinned PI-v3 snapshot, seed, layouts, data contract, and simulator, the legacy all-cross-attention forward produced 0/10 successes and score 0; the canonical interleaved forward produced 5/10 and score 57. QwenOFT and QwenGR00T do not execute the PI-v3 action-head path and were not changed by that correction.

## Configuration

`deploy.yml` keys to check before evaluation: `starvla_root`, `checkpoint_path`, `starvla_server_host`, `starvla_server_port`, `unnorm_key`, `use_ddim`, `num_ddim_steps`, `image_size`, `execute_horizon` (number of actions executed before requesting a new predicted chunk), `include_state` (`auto` reads the checkpoint config; an explicit boolean overrides it), `require_runtime_contract` (rejects a server that cannot prove it applies the released checkpoint's RGB/state/action contract), and `required_pi_v3_forward` (set by the dedicated released-checkpoint entry point when the manifest requires a particular PI-v3 forward).

`include_state: auto` reads `datasets.vla_data.include_state` from `config.yaml`, then falls back to `config.full.yaml` and finally `false`. `STARVLA_INCLUDE_STATE` remains the highest-priority explicit override.

Environment variables used by the adapter scripts:

| Variable | Notes |
|---|---|
| `STARVLA_EXECUTE_HORIZON` | Overrides the number of actions executed from each predicted chunk. |
| `STARVLA_IMAGE_SIZE` | Overrides the input image size passed to the adapter. |
| `STARVLA_INCLUDE_STATE` | Explicitly overrides checkpoint-driven proprioceptive state selection. |
| `STARVLA_UNNORM_KEY` | Selects the checkpoint normalization statistics. |
| `STARVLA_CPU_THREADS` | Fallback CPU thread count for policy-process imports when OMP/MKL limits are unset (default: 8). |

The scripts also read `STARVLA_CKPT_PATH`, `STARVLA_ROOT`, and `STARVLA_SERVER_PID`, plus the training overrides listed above.
