# ME-Dex-1.0

**Contributor:** Li Auto ME-Dex Team | **Paper:** [Technical Report](https://machembodied.com/ME-Dex/ME-Dex1.0.html) | **Original code:** https://github.com/MachEmbodied/ME-Dex-1.0

`ME_Dex_1_0` is the XPolicyLab adapter for RoboTwin. It supports
`bench_name=RoboTwin`, `env_cfg_type=arx_x5`, and `action_type=joint`.

## Installation

```bash
conda activate <policy_env>
cd XPolicyLab/policy/ME_Dex_1_0
bash install.sh
```

Install RoboTwin separately in `<robotwin_env>` following its official instructions.

## Evaluation

Use the [RoboSandbox runner](../../evaluation/MIGRATION.md). Set `action_type` and the training run’s `checkpoint_seed` in `deploy.yml`. The launch seed controls the environment. Use `EVAL_ENV_TYPE=debug` for a simulated input stream. This adapter requires `NUM_ENVS=1`.

```bash
cd XPolicyLab/policy/ME_Dex_1_0
bash eval.sh <bench_name> <task_name> <ckpt_name> <env_cfg_type> <seed> \
  <policy_gpu_id> <env_gpu_id> <policy_conda_env> <eval_env_conda_env>
```

## Training

The reference Clean50 training code is in `training/`. It includes the data loader,
configuration, distributed entry point, and the RoboTwin tactile replay collector.

```bash
cd XPolicyLab/policy/ME_Dex_1_0
python -m pip install -r training/requirements.txt
torchrun --nnodes=2 --nproc_per_node=16 \
  -m training.train --config training/configs/clean50_uni.yaml
```

Set the dataset, T5 cache, initialization checkpoint, tactile checkpoint, and Wan2.2
paths in `training/configs/clean50_uni.yaml` before starting a run. Set `model.topology`
to `full_joint` or `h_bridge` for the corresponding attention topology.

`training/robotwin_tactile/tactile_force_field.py` is the simulator-side collector used
to replay the original Clean50 demonstrations and append aligned three-axis tactile
fields. Its integration and configuration are documented in
`training/robotwin_tactile/README.md`.

The released checkpoint reports 88.9% on Clean, 71.9% on Random, and 80.4% average on
the RoboTwin benchmark.
