# Mem_0

**Contributor:** RoboDojo Team | **Paper:** Mem-0 technical report | **arXiv:** TBD | **Original code:** See vendored `Mem_0/`.

`Mem_0` adapts the Mem-0 policy to XPolicyLab/RoboDojo. It pairs a Qwen3-VL-2B execution module with a Qwen3-VL-8B planning module: single-stage tasks use task type `M1` (execution only), multi-stage tasks use `Mn` (planning + execution, with planning served via vLLM at eval). Integration scripts live at this directory level; the vendored upstream implementation lives in `Mem_0/`.

Shared conventions — argument meanings, checkpoint naming, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

```bash
cd XPolicyLab/policy/Mem_0
bash install.sh mem0  # optional arg: conda env name
conda activate <policy_env>  # e.g. mem0
```

Read `INSTALLATION.md` before first use: Mem_0 uses three environments — `mem0` (execution/inference, created by `install.sh`), `llama_factory` (planning training, created by `install_planning.sh`), and `vllm` (Mn planning inference, name overridable via `CONDA_ENV_VLLM`) — plus Qwen3-VL-2B/8B backbone downloads via `python scripts/_download.py` that `install.sh` does not perform.

## Data Processing

Converts XPolicyLab trajectory HDF5 into a Mem_0 LeRobot dataset at `data/<bench_name>-<ckpt_name>-<env_cfg_type>-<action_type>-lerobot`. The optional `task_type` argument selects `M1` (single-stage, default) or `Mn` (multi-stage planning; needs `language_annotation.json` via `LANGUAGE_ANNOTATION` unless an annotation already exists under `Mem_0/xpolicylab_adapter/language_annotation/<task>/`). `TASK_INSTRUCTION` optionally sets the M1 instruction / Mn global task (default `<ckpt_name>`).

The output keys deviate from the [official LeRobot converters](../../README.md#official-lerobot-conversion): a single `observation.image.head_camera` view, a 16-dim `observation.state`, and per-episode subtask annotations for Mn planning. Only the bundled `Mem_0/xpolicylab_adapter/xpolicylab_to_lerobot.py` (which `process_data.sh` invokes) produces this layout; official-converter output is not consumed directly.

Frames come from the trajectory image bits through `decode_image_bit`, so training sees the same RGB that evaluation feeds. The converters also accept `--use-preview` (`USE_PREVIEW=1` for the multi-task `process_data_batch.sh`), which skips the per-frame JPEG decode by reading `preview_video/episode_*_<camera>.mp4` instead. That is faster, but those files are written outside XPolicyLab, so their channel order is not guaranteed — only opt in for previews you know store true RGB.

```bash
cd XPolicyLab/policy/Mem_0
bash process_data.sh <bench_name> <ckpt_name> <env_cfg_type> <action_type> [expert_data_num] [M1|Mn]

# Example: M1 conversion with 3 episodes
bash process_data.sh RoboDojo test_data arx_x5 joint 3 M1

# Example: Mn conversion with all episodes (empty expert_data_num keeps all while passing task_type)
bash process_data.sh RoboDojo cover_blocks arx_x5 joint "" Mn
```

## Training

`train.sh` trains the execution module (torchrun, Qwen3-VL-2B), the planning module (LLaMA-Factory LoRA SFT + merge, Qwen3-VL-8B, Mn data), or `both` in sequence — the optional 7th argument `train_module` defaults to `both`. M1 tasks must pass `execution` explicitly; Mn tasks use `both`, or `planning` when execution weights already exist.

```bash
cd XPolicyLab/policy/Mem_0
bash train.sh <bench_name> <ckpt_name> <env_cfg_type> <action_type> <seed> <gpu_id> [train_module]

# Example: M1 execution-only training on GPU 0
bash train.sh RoboDojo test_data arx_x5 joint 42 0 execution

# Example: Mn full pipeline (execution first, then planning) on eight GPUs
bash train.sh RoboDojo cover_blocks arx_x5 joint 42 0,1,2,3,4,5,6,7 both
```

Checkpoints follow the `checkpoints/<bench_name>-<ckpt_name>-<env_cfg_type>-<action_type>-<seed>/` convention. Execution tunables include `BATCH_SIZE`, `TRAIN_STEPS`, `NORM_STATS_PATH`, `REPO_ID`, and `ALLOW_NO_QWEN`; planning tunables include `LLAMAFACTORY_ROOT`, `CONDA_ENV_LLAMAFACTORY`, `EXPORT_DIR`, `ALLOW_NO_QWEN8B`, and `DRY_RUN` (see the `train.sh` header for the full list).

## Evaluation

Use the [RoboSandbox runner](../../evaluation/MIGRATION.md). Set `action_type` and the training run’s `checkpoint_seed` in `deploy.yml`. The launch seed controls the environment. This adapter requires `NUM_ENVS=1`.

```bash
cd XPolicyLab/policy/Mem_0
bash eval.sh <bench_name> <task_name> <ckpt_name> <env_cfg_type> <seed> \
  <policy_gpu_id> <env_gpu_id> <policy_conda_env> <eval_env_conda_env>
```

For Mn tasks start the planner with `setup_eval_planning_server.sh` and set `VLLM_URL` or `vllm_url` before launching evaluation. M1 only needs the local execution model. Set `state_stats_path` when passing an absolute checkpoint path.

## Configuration

`deploy.yml` keys to check before evaluation: `action_dim`, `device`, `image_size`, `norm_way`, `task_type`, `execution_ckpt`, `state_stats_path`, `planning_module_config_path`, `vllm_url`, `global_task`, `action_horizon`.

`planning_module_config_path` must point at an existing file even for `M1`, because the upstream agent builds its planner unconditionally; the adapter fails at startup with an explicit message rather than inside OmegaConf.

## Deploy loop

The first observation starts the episode. `get_action` returns one action at a time so the MemoryBank can update between actions. A subtask transition replans on the same frame without advancing the simulator. `reset()` clears the episode state while retaining weights.
