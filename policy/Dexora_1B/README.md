# Dexora_1B

**Contributor:** RoboDojo Team | **Paper:** Dexora: Open-source VLA for High-DoF Bimanual Dexterity | **arXiv:** https://arxiv.org/abs/2605.18722 | **Original code:** https://github.com/dexoravla/Dexora

`Dexora_1B` adapts the Dexora 1B vision-language-action model for high-DoF bimanual dexterity to XPolicyLab/RoboDojo. The adapter ships only evaluation-side integration; there is no vendored upstream tree — point `DEXORA_ROOT` (or the `dexora_root` key in `deploy.yml`) at your local Dexora checkout.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

No top-level `install.sh`. Install the upstream Dexora project in its own environment (e.g. `dexora`), then keep this directory on `PYTHONPATH` so the policy process can import the adapter.

## Data Processing

No top-level `process_data.sh`. The adapter expects data in the format consumed by the upstream project; follow the upstream Dexora README when custom conversion is required.

## Training

No top-level `train.sh`. Train with the upstream Dexora recipe, then point the checkpoint settings at the exported checkpoint — either `checkpoint_path` in `deploy.yml` or the `DEXORA_CKPT_PATH` environment variable (e.g. `.../checkpoints/dexora-1b-posttrain/checkpoint-50000/ema/model.safetensors`).

## Evaluation

Use the [RoboSandbox runner](../../evaluation/MIGRATION.md). Set `action_type` and the training run’s `checkpoint_seed` in `deploy.yml`. The launch seed controls the environment. Use `EVAL_ENV_TYPE=debug` for a simulated input stream. Set `NUM_ENVS` to select the number of parallel slots.

`DEXORA_ROOT` must be set (the policy process aborts without it); `ckpt_name` may also be a relative checkpoint path inside the Dexora checkout, e.g. `dexora-1b-posttrain/checkpoint-50000`:

```bash
cd XPolicyLab/policy/Dexora_1B
export DEXORA_ROOT=/path/to/Dexora
bash eval.sh <bench_name> <task_name> <ckpt_name> <env_cfg_type> <seed> \
  <policy_gpu_id> <env_gpu_id> <policy_conda_env> <eval_env_conda_env>

# Example: evaluate a trained cotrain checkpoint on stack_bowls
bash eval.sh RoboDojo stack_bowls RoboDojo-cotrain-arx_x5-joint-0 arx_x5 0 0 0 <policy_conda_env> <eval_env_conda_env>
```

## Configuration

`deploy.yml` keys to check before evaluation: `dexora_root`, `checkpoint_path`, `config_path`, `stats_file`, `text_encoder_path`, `vision_encoder_path`, `hf_home`, `hf_hub_cache`, `hf_offline`, `local_files_only`, `allow_default_robot_dims`, `input_color_order`.

`input_color_order` defaults to `rgb` and should stay there for any checkpoint trained on XPolicyLab data, which is RGB end to end. Set it to `bgr` only if this adapter is loading a checkpoint trained on an externally prepared dataset that stores BGR frames — then, and only then, evaluation has to feed BGR to match training.

Dexora-specific environment variables: `DEXORA_ROOT` (required; local Dexora checkout), `DEXORA_CKPT_PATH` (explicit checkpoint file), `DEXORA_CONFIG_PATH` (defaults to `<dexora_root>/configs/base.yaml`), `DEXORA_T5` (defaults to `google/t5-v1_1-xxl`), and `DEXORA_SIGLIP` (defaults to `google/siglip-so400m-patch14-384`).
