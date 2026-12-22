# demo_policy

**Contributor:** RoboDojo Team | **Paper:** Not applicable — XPolicyLab demo adapter | **arXiv:** Not applicable | **Original code:** Not applicable

This adapter runs the policy in a separate process. The policy requests observations, predicts two hold actions per active slot and sends one step at a time. It uses the current robot readings and never loads weights. The environment owns reset and scoring. See the [migration guide and reusable prompt](../../evaluation/MIGRATION.md) for adapting an existing policy.

Shared argument meanings, checkpoint naming and `EVAL_ENV_TYPE` are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

From the XPolicyLab checkout, initialize the pinned private SDK with an account that has access. Run `bash install.sh` in each Python environment used for evaluation. It installs XPolicyLab and the SDK as two editable packages. The simulator environments also need their own dependencies and assets.

```bash
git submodule update --init third_party/robosandbox_api
cd policy/demo_policy
bash install.sh
```

## Data Processing

The stub prints `data/<bench_name>-<ckpt_name>-<env_cfg_type>`. The optional trailing argument is an episode count placeholder.

```bash
bash process_data.sh <bench_name> <ckpt_name> <env_cfg_type> [expert_data_num]

# Example
bash process_data.sh RoboDojo stack_bowls arx_x5
```

## Training

The training stub creates `checkpoints/<bench_name>-<ckpt_name>-<env_cfg_type>-<seed>/`.

```bash
bash train.sh <bench_name> <ckpt_name> <env_cfg_type> <seed> <gpu_id>

# Example
bash train.sh RoboDojo cotrain arx_x5 0 0
```

`demo_policy` never loads weights. Real adapters can use the checkpoint name or path to locate their own weights.

## Evaluation

```bash
cd XPolicyLab/policy/demo_policy
bash eval.sh <bench_name> <task_name> <ckpt_name> <env_cfg_type> <seed> \
  <policy_gpu_id> <env_gpu_id> <policy_conda_env> <eval_env_conda_env>

# Example
EVAL_ENV_TYPE=debug bash eval.sh RoboDojo stack_bowls demo arx_x5 0 0 0 current current
```

Use `current` for the active interpreter or pass the two Conda environment names. An empty checkpoint string or `null` preserves the deployment default.

### 1. Check the SDK on a CPU

To test the SDK in one process, run its [standalone demo](../../third_party/robosandbox_api/demos/consumer/evaluation/demo_policy.py) from this directory after installation.

```bash
python ../../third_party/robosandbox_api/demos/consumer/evaluation/demo_policy.py --stagger
```

The SDK example has its own small policy. It uses the same prediction and observation schedule as this adapter. One robot finishes early, so the last step uses `env_ids=[0, 2]` and the result still has three step counts. The [SDK guide](../../third_party/robosandbox_api/docs/consumer-guide.md#drive-a-batch-policy) explains the trace.

### 2. Run the XPolicyLab adapter

Run the following commands from `policy/demo_policy`. Each process can use either a Conda environment name or `current`, which selects the Python interpreter from the shell that started `eval.sh`. The first run uses the default four steps. The second tests JPEG observations and a final prediction with only one step left.

```bash
EVAL_ENV_TYPE=debug NUM_ENVS=3 bash eval.sh RoboDojo stack_bowls demo arx_x5 0 0 0 current current
EVAL_ENV_TYPE=debug DEBUG_OBS_ENCODED=1 NUM_ENVS=1 EVAL_MAX_STEPS=5 \
  bash eval.sh RoboDojo stack_bowls demo arx_x5 0 0 0 current current
```

The first run reports `[4, 4, 4]` control steps. The second should print

```text
[ENV] debug num_envs=1 image_encoding=jpeg
[POLICY] Control steps by slot: [5]
[ENV] Scores: [1.0]
[MAIN] eval finished
```

The synthetic robot has two six-joint arms and one gripper control each. Debug accepts `arx_x5` and `aloha_agilex` with one to eight slots. The mock score measures the fraction of the step budget used. Simulator success requires a separate evaluation.

### 3. Reuse one model across rounds

Debug defaults to one round. Set `EVAL_EPISODES` to the number of rounds per requested slot. This example evaluates six trials in one policy process.

```bash
EVAL_ENV_TYPE=debug EVAL_EPISODES=3 NUM_ENVS=2 EVAL_TIMEOUT_S=60 \
  bash eval.sh RoboDojo stack_bowls null arx_x5 7 0 0 current current
```

The examiner requests seeds `[7, 8]`, `[9, 10]` and `[11, 12]`, issues a fresh grant per round and prints `3 rounds, 6 trials, mean score=1.000000`. The runner loads the model once and calls `eval_one_episode` (which calls `policy_manager.reset()`) for each round, closing the model after the last one. A task or robot schema change requires a new launch.

`EVAL_TIMEOUT_S` defaults to 3600 seconds per policy round. Allow time for model loading and shutdown. A policy timeout, `SIGINT` or `SIGTERM` stops the policy process group. Simulator startup, reset and scoring run separately. A native simulator call must return before the examiner can finish its own cleanup.

### 4. Verify both loops

Run these checks from the XPolicyLab root with the SDK checkout initialized. They cover single and multiple slots, joint and pose actions over RPC, partial batches, invalid predictions, image decoding, scoring and process cleanup. Simulator-specific tests use CPU substitutes for physics.

```bash
python -m unittest discover -s tests -p 'test_sandbox*.py' -v
python -m unittest discover -s tests -p 'test_demo_loop.py' -v
python -m unittest discover -s tests -p 'test_eval_worker.py' -v
```

Check that the tests run. Discovery reports a skip when the SDK checkout is absent.

### Configure an evaluation

`eval.sh` takes nine arguments. The fifth is the seed. Each predicted action specifies its own arm targets.

| Source | Settings |
| --- | --- |
| [`deploy.yml`](deploy.yml) | Only `policy_name`, `ckpt_name` and `action_horizon` are accepted by the demo. A checkpoint passed via `eval.sh` overrides `ckpt_name`. An empty string or `null` preserves the YAML default. |
| [Examiner](../../evaluation/examiner.py) | Requests the benchmark, task and robot. Optional `NUM_ENVS` and `EVAL_MAX_STEPS` override provider defaults. The examiner checks the advertised slot limit and validates the requested configuration. For RoboTwin the task YAML selects the physical robot. |
| [`EnvManager`](../../evaluation/managers.py) | Each slot must match the requested task. Declared benchmark and robot labels must agree. Missing `bench_name` and `env_cfg_type` default to `None`. The first active slot supplies the model's robot description and schemas. All active slots must share those schemas. |
| Trusted local launch | When the provider reports seeds, `model_cfg["seeds"]` contains the list and `model_cfg["seed"]` its first value. An unseeded round and a restricted SDK credential alone supply neither key. |

The examiner publishes the final JSON after the policy, session and RPC server shut down successfully. It records the model selectors, checkout revisions or package versions, requested and actual parallelism, session limits and per-trial step limits and counts. A missing accepted seed appears as `null`. For generic providers, slots already done at reset appear in `inactive_slots` and contribute no score. An active slot must finish its full evaluation budget.

### Implement a policy

[deploy.py](deploy.py) exposes one entry point, `eval_one_episode(env_manager, policy_manager)`. One slot and many slots follow the same loop.

1. Call `policy_manager.prepare_case(env_manager.case_metadata())` and `policy_manager.reset()` at the start of the episode.
2. While `not env_manager.is_done`, read `env_ids = env_manager.active_env_ids`, fetch observations via `env_manager.get_obs(env_ids=env_ids)["observations"]`, and call `policy_manager.update_obs(obs_list, env_ids=env_ids)`. The demo [Model](model.py) implements the shared [ModelPolicy](../../policy_template.py) interface and stores each RGB observation by its original slot ID.
3. When the previous chunk is exhausted, call `policy_manager.get_action(env_ids=env_ids)`. Check that every slot has a nonempty chunk of the same length and validate all actions before sending the first step.
4. Send one step with `env_manager.take_action(current_actions, env_ids=env_ids)`. Check `executed` by original slot ID. Refresh the active IDs and observations before the next step, keeping the remaining actions tied to their original IDs.
5. Call `policy_manager.on_trial_end({})` when the episode completes.

For `env_ids=[2, 0]`, `chunks[0][1]` is the second action for slot 2. If slot 0 finishes, the next step sends only slot 2's action. A single slot still returns `[[action_0, action_1]]`. A policy limited to one slot declares `max_num_envs = 1` and uses these same methods. Environment calls default to all slots. `policy_manager.get_action()` defaults to the IDs in the last observation batch, in order.

Each arm supplies exactly one of `joint_state` and `ee_pose` when both are supported. RoboTwin requires both arms to use the same field. When a joint reading is unavailable the demo uses both poses if available. A mixed pair anywhere in a prediction rejects the whole chunk before execution. `action_dim(spec)` gives the default width. Use `len(flatten_action(action, spec))` for the current action. On the mock robot these widths are 14 for two joint targets and 16 for two poses, including the grippers.

`EVAL_ENV_TYPE=sim` selects RoboDojo or RoboTwin. See the [SDK adapter guide](../../third_party/robosandbox_api/adapters/README.md) for simulator checkouts and assets. The examiner first checks `ROBODOJO_ROOT` or `ROBOTWIN_ROOT`, then checks the parent of XPolicyLab for the benchmark configuration. This supports `<RoboDojo>/XPolicyLab/` and `<RoboTwin>/XPolicyLab/`. The SDK checkout's own simulator submodule is the last fallback. For standalone wheel installations, set the relevant root explicitly. RoboDojo steps all active slots together. RoboTwin has one slot.

### Simulator behavior

Debug uses consecutive seeds. Restricted sessions run valid slots to the full control limit. The adapters keep each native verdict once reached. The examiner rejects incomplete trials and non-finite scores.

- **RoboDojo** reads layouts from `<RoboDojo>/Assets/Eval_Layout/RoboDojo/<env_cfg_type>/<seed>/`. The task specifies the default total (usually 25 or 50). Use `EVAL_NUM` for a smaller total, or `EVAL_EPISODES` for rounds multiplied by requested `NUM_ENVS`. Both respect the native task limit. The simulator's clutter limit can reduce concurrency without reducing the target. Padding and unstable layouts are excluded. With three remaining layouts and two slots the batches are `[0, 1]` and `[2, None]`. If layouts run out, the report contains the actual count. Zero valid trials fail the run.
- **RoboTwin** uses one slot, defaults to 100 trials and starts at `100000 * (1 + seed)`. The expert filters scenes, then the policy receives the accepted seed and generated instruction. Keep `EVAL_EPISODES` the same for paired runs because it also determines the instruction candidate count. `ROBOTWIN_TASK_CONFIG` selects the task YAML, defaulting to `demo_clean`. Both `demo_clean` and `demo_randomized` use `aloha-agilex`. Passing `arx_x5` selects a compatible action profile. A simulator fault before the first completed action consumes a seed. Five consecutive such faults abort the task.

Simulation writes `_result.json` to a fresh subdirectory of `EVAL_RESULT_DIR` (default `./eval_result`). It includes the target, valid trial count, per-layout or per-seed results, success rate, normalized mean and percentage score. RoboTwin also writes its success rate to `_result.txt`. For RoboDojo, PhysX faults discard the affected layouts and replay the other live slots. A fatal simulator exit restarts the process from the last completed batch during the same invocation. `ROBODOJO_MAX_BASH_RETRIES` limits attempts (default 10).

### Join an existing episode

An external examiner can launch the following command from the XPolicyLab root with both packages installed. It must supply a short-lived `SessionAuth` JSON object through stdin and close the stream. Running the command alone waits for input. For a self-contained run, use `eval.sh` above.

```bash
python -m XPolicyLab.evaluation.runner --policy demo_policy
```

This template uses RoboSandbox sessions. See [AHA_WAM](../AHA_WAM/README.md) for an existing WebSocket deployment.
