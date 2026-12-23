# PrismWAM

**Contributor:** PrismWAM contributors | **Paper:** PrismWAM: Decoupling State Representations in World Action Models | **arXiv:** https://arxiv.org/abs/2610.26564 | **Original code:** https://github.com/THUSI-Lab/PrismWAM

`PrismWAM` adapts the PrismWAM RGB/depth world action model to XPolicyLab for RoboTwin 2.0
(`aloha_agilex`) and RoboDojo (`arx_x5`), with 14-D absolute joint actions (`action_type=joint`).
For RoboTwin it also serves PrismWAM\*.
Integration scripts live at this directory level; the vendored upstream implementation lives in `PrismWAM/`.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

Requires Linux x86-64, an NVIDIA GPU and the CUDA 12.8 toolkit (`nvcc`). `install.sh` creates a
conda-forge environment, installs PyTorch, the vendored `PrismWAM/` and this XPolicyLab checkout.
The simulator client keeps its own environment.

```bash
cd XPolicyLab/policy/PrismWAM
bash install.sh            # environment name, default: prismwam
conda activate prismwam
```

## Model Assets

```bash
bash download_checkpoint.sh prismwam/robotwin   # or prismwam/robodojo, prismwam_star/robotwin; writes checkpoints/<name>/
```

Each folder holds the model, its VAEs and action statistics. The T5 text encoder is fetched into
`PrismWAM/weights/` on first use (set `PRISMWAM_WEIGHTS_ROOT` to use another location);
`prismwam_star/robotwin` (PrismWAM\*) also fetches the CLIP image encoder of Wan2.1-I2V-14B-480P there.

## Data Processing

Training reads the native RGB/depth HDF5 recordings, not the LeRobot exports, plus the recipe's
statistics and text cache.

```bash
bash process_data.sh BENCH CHECKPOINT ROBOT joint COMMAND [ARGS...]
# Example: RoboDojo episode index
bash process_data.sh RoboDojo my_run arx_x5 joint robodojo-index \
  --root /path/to/data/robodojo --output /path/to/data/robodojo/index.json
```

Arguments after the first four go to `PrismWAM/scripts/prepare_data.py`; the statistics and text
cache are built the same way ([data preparation](PrismWAM/docs/data.md)).

## Training

```bash
bash train.sh BENCH CHECKPOINT ROBOT joint SEED GPU_IDS RECIPE stage1_depth|stage2_joint [KEY=VALUE...]
# Example: RoboTwin, Stage 1 then Stage 2
bash train.sh RoboTwin my_run aloha_agilex joint 42 0,1,2,3,4,5,6,7 robotwin stage1_depth paths.data_root=/path/to/data
bash train.sh RoboTwin my_run aloha_agilex joint 42 0,1,2,3,4,5,6,7 robotwin stage2_joint paths.data_root=/path/to/data
```

Recipes are `PrismWAM/configs/<recipe>/<stage>.yaml`; Stage 2 starts from the Stage-1 checkpoint
under `outputs/<run>/<recipe>/stage1_depth/`. For multi-node runs set `NNODES`, `NODE_RANK` and
`MASTER_ADDR`; the global batch stays fixed. Export a trained Stage-2 checkpoint as a model folder
with `PrismWAM/scripts/export_model.py`.

## Evaluation

Use the [RoboSandbox runner](../../evaluation/MIGRATION.md). Set `action_type` and the training run’s `checkpoint_seed` in `deploy.yml`. The launch seed controls the environment. Use `EVAL_ENV_TYPE=debug` for a simulated input stream. Set `NUM_ENVS` to select the number of parallel slots.

The benchmark selects the model recipe. Enable depth on all three cameras in the simulator and grant depth access to the policy. Set `depth_scale` to convert the simulator’s depth units to millimetres (1000 for metres, 1 for millimetres).

```bash
cd XPolicyLab/policy/PrismWAM
EVAL_DEPTH=1 bash eval.sh RoboTwin adjust_bottle checkpoints/prismwam/robotwin aloha_agilex 0 0 0 prismwam RoboTwin
```

## Configuration

`model_path` overrides `ckpt_name`. Configure `camera_map`, `depth_key`, `depth_scale`, `device`, `dtype` and `inference_seed` in `deploy.yml`. Denoising steps, replanning interval and normalization come from the model folder.
