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

Set `EVAL_EPISODES` to the target number of trials per effective slot. The default is one. This example evaluates six trials in one policy process.

```bash
EVAL_ENV_TYPE=debug EVAL_EPISODES=3 NUM_ENVS=2 EVAL_TIMEOUT_S=60 \
  bash eval.sh RoboDojo stack_bowls null arx_x5 7 0 0 current current
```

The examiner requests seeds `[7, 8]`, `[9, 10]` and `[11, 12]`, issues a fresh grant per round and prints `3 rounds, 6 trials, mean score=1.000000`. The runner loads the model once and calls `prepare_case` and `eval_one_episode` (which calls `policy_manager.reset()`) for each round, closing the model after the last one. A task or robot schema change requires a new launch.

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

```bash
bash eval.sh <bench_name> <task_name> <ckpt_name> <env_cfg_type> <seed> \
  <policy_gpu_id> <env_gpu_id> <policy_env> <eval_env>
```

| Source | Settings |
| --- | --- |
| [`deploy.yml`](deploy.yml) | Only `policy_name`, `ckpt_name` and `action_horizon` are accepted by the demo. A checkpoint passed via `eval.sh` overrides `ckpt_name`. An empty string or `null` preserves the YAML default. |
| [Examiner](../../evaluation/examiner.py) | Requests the benchmark, task and robot. Optional `NUM_ENVS` and `EVAL_MAX_STEPS` override provider defaults. The examiner checks the advertised slot limit and verifies the resolved robot before reset. RoboTwin accepts equivalent names such as `ARX-X5` and `arx_x5`. |
| [`EnvManager`](../../evaluation/managers.py) | Reads the effective `num_envs`, `bench_name`, `task_name`, `env_cfg_type` and specs from the session. `get_robot_description()` supplies arm joint counts and gripper control widths for `get_robot_action_dim_info`. |
| Trusted local launch | The examiner shares the reported seeds separately. `model_cfg["seeds"]` contains the list and `model_cfg["seed"]` its first value. A restricted SDK credential alone supplies neither key. |

### Implement a policy

[deploy.py](deploy.py) exposes one entry point, `eval_one_episode(env_manager, policy_manager)`. One slot and many slots follow the same loop.

1. Call `policy_manager.reset()` at the start of the episode.
2. While `not env_manager.is_done`, read `env_ids = env_manager.active_env_ids`, fetch observations via `env_manager.get_obs(env_ids=env_ids)["observations"]`, and call `policy_manager.update_obs(obs_list, env_ids=env_ids)`. The manager adds `env_idx` before handing the RGB observations to [Model.update_obs(obs_list)](model.py).
3. When the previous chunk is exhausted, call `policy_manager.get_action(env_ids=env_ids)`. Check that every slot has a nonempty chunk of the same length and validate all actions before sending the first step.
4. Send one step with `env_manager.take_action(current_actions, env_ids=env_ids)`. Check `executed` by original slot ID. Refresh the active IDs and observations before the next step, keeping the remaining actions tied to their original IDs.

For `env_ids=[2, 0]`, `chunks[0][1]` is the second action for slot 2. If slot 0 finishes, the next step sends only slot 2's action. A single slot still returns `[[action_0, action_1]]`. A policy limited to one slot declares `max_num_envs = 1` and uses these same methods. Environment calls default to all slots. `policy_manager.get_action()` defaults to the IDs in the last observation batch, in order.

Each arm supplies exactly one of `joint_state` and `ee_pose` when both are supported. RoboTwin requires both arms to use the same field. When a joint reading is unavailable the demo uses both poses if available. A mixed pair anywhere in a prediction rejects the whole chunk before execution. `action_dim(spec)` gives the default width. Use `len(flatten_action(action, spec))` for the current action. On the mock robot these widths are 14 for two joint targets and 16 for two poses, including the grippers.

`EVAL_ENV_TYPE=sim` selects RoboDojo or RoboTwin. See the [SDK adapter guide](../../third_party/robosandbox_api/adapters/README.md) for simulator checkouts and assets. The examiner first checks `ROBODOJO_ROOT` or `ROBOTWIN_ROOT`, then checks the parent of XPolicyLab for the benchmark configuration. This supports `<RoboDojo>/XPolicyLab/` and `<RoboTwin>/XPolicyLab/`. The SDK checkout's own simulator submodule is the last fallback. For standalone wheel installations, set the relevant root explicitly. RoboDojo steps all active slots together. RoboTwin has one slot.

### Simulator behavior

Debug uses consecutive seeds. The simulator providers use the conventions below. The examiner accepts a score only after all slots report completion. It checks the step counts and requires a finite score per slot. The restricted SDK session keeps success private and runs valid trials to the step limit, recording success internally.

- **RoboDojo** uses `Assets/Eval_Layout/RoboDojo/<env_cfg_type>/<seed>/`. Make the assets available at `<RoboDojo>/Assets`. The seed selects the directory for all rounds. Layout indices start at zero. With two slots, a first batch of `[0, 1]` that loses one slot to instability needs a second batch of `[2, None]` to obtain two valid scores. Unstable layouts and padding are excluded. Exhausting layouts before the target is reached fails the run. For tasks ending in `_random`, the simulator's `clutter_env_limit` caps parallelism (default 5). The target is the effective slot count times `EVAL_EPISODES`.
- **RoboTwin** uses one slot and starts at `100000 * (1 + seed)`. The native expert filters out unsolvable scenes. The policy receives the selected scene's instruction and the accepted seed. Each subsequent search starts after the accepted seed. `ROBOTWIN_TASK_CONFIG` defaults to `demo_clean`. Set it to `demo_randomized` to evaluate on randomized scenes with unseen backgrounds when background randomization is active.

### Join an existing episode

An external examiner can launch the following command from the XPolicyLab root with both packages installed. It must supply a short-lived `SessionAuth` JSON object through stdin and close the stream. Running the command alone waits for input. For a self-contained run, use `eval.sh` above.

```bash
python -m XPolicyLab.evaluation.runner --policy demo_policy
```

This template uses RoboSandbox sessions. See [AHA_WAM](../AHA_WAM/README.md) for an existing WebSocket deployment.
