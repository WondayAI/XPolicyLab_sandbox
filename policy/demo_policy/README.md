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

Stub — prints the standard output naming convention without converting data. The optional trailing argument is an episode-limit placeholder:

```bash
bash process_data.sh <bench_name> <ckpt_name> <env_cfg_type> <action_type> [expert_data_num]

# Example
bash process_data.sh RoboDojo stack_bowls arx_x5 joint
```

## Training

Stub — creates the conventional checkpoint directory `checkpoints/<bench_name>-<ckpt_name>-<env_cfg_type>-<action_type>-<seed>/` and prints where real training code should write:

```bash
bash train.sh <bench_name> <ckpt_name> <env_cfg_type> <action_type> <seed> <gpu_id>

# Example
bash train.sh RoboDojo cotrain arx_x5 joint 0 0
```

`demo_policy` does not read this directory during evaluation; real adapters load weights from their own checkpoint path.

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
EVAL_ENV_TYPE=debug NUM_ENVS=3 bash eval.sh RoboDojo stack_bowls demo arx_x5 joint 0 0 0 current current
EVAL_ENV_TYPE=debug DEBUG_OBS_ENCODED=1 NUM_ENVS=1 EVAL_MAX_STEPS=5 \
  bash eval.sh RoboDojo stack_bowls demo arx_x5 ee 0 0 0 current current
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

Set `EVAL_EPISODES` to the number of reset rounds **per slot**. The default is one. This example evaluates six trials in one policy process.

```bash
EVAL_ENV_TYPE=debug EVAL_EPISODES=3 NUM_ENVS=2 EVAL_TIMEOUT_S=60 \
  bash eval.sh RoboDojo stack_bowls null arx_x5 joint 7 0 0 current current
```

The examiner requests seeds `[7, 8]`, `[9, 10]` and `[11, 12]`, issues a fresh grant per round and prints `3 rounds, 6 trials, mean score=1.000000`. The runner loads the model once and calls `prepare_case` and `eval_one_episode` (which calls `policy_manager.reset()`) for each round, closing the model after the last one. A task or robot schema change requires a new launch.

`EVAL_TIMEOUT_S` defaults to 3600 seconds per policy round. Allow time for model loading on the first round and shutdown on the last. A timeout aborts the run, revokes the grant, stops the policy process group and closes the session. This deadline covers the policy call. Simulator startup, reset and scoring are separate operations.

### 4. Verify both loops

Run the integration suite from the XPolicyLab root with the SDK checkout initialized. It compares observations' slot IDs, actions and scores for both control modes and one or three slots. It also checks early completion, invalid predictions, image decoding, configuration and process launch.

```bash
python -m unittest discover -s tests -p 'test_sandbox*.py' -v
```

Check that the tests run. Discovery reports a skip when the SDK checkout is absent.

### Configure an evaluation

The local launcher keeps the existing argument order.

```bash
bash eval.sh <bench_name> <task_name> <ckpt_name> <env_cfg_type> <action_type> <seed> \
  <policy_gpu_id> <env_gpu_id> <policy_env> <eval_env>
```

| Source | Settings |
| --- | --- |
| [`deploy.yml`](deploy.yml) | `policy_name`, `ckpt_name` and `action_horizon`. Pass a checkpoint or `action_type` via `eval.sh` to override policy defaults (checkpoint resolution / output space); empty (`""`) or `null` preserves them. |
| [Examiner](../../evaluation/examiner.py) | Requests the benchmark, task and robot. Optional `NUM_ENVS` and `EVAL_MAX_STEPS` override provider defaults. The examiner checks the advertised slot limit and verifies the resolved robot before reset. It treats hyphens and underscores as equivalent in robot names. |
| [`EnvManager`](../../evaluation/managers.py) | Reads the effective `num_envs`, `bench_name`, `task_name`, `env_cfg_type` and specs from the session. `get_robot_description()` supplies arm joint counts and gripper control widths for `get_robot_action_dim_info`. |
| Trusted local launch | The examiner requests consecutive seeds starting at the supplied seed and passes the actual reset seeds separately. `model_cfg["seeds"]` contains the list and `model_cfg["seed"]` its first value. A restricted SDK credential alone supplies neither key. |

### Implement a policy

Start with [deploy.py](deploy.py). Its single function `eval_one_episode(env_manager, policy_manager)` contains the complete loop (no `*_batch` functions). One slot and many slots follow the same steps:

1. Call `policy_manager.reset()` at the start of the episode.
2. While `not env_manager.is_done`, read `env_ids = env_manager.active_env_ids`, fetch observations via `env_manager.get_obs(env_ids=env_ids)["observations"]`, and call `policy_manager.update_obs(obs_list, env_ids=env_ids)`. The manager adds `env_idx` before handing the RGB observations to [Model.update_obs(obs_list)](model.py).
3. Call `actions = policy_manager.get_action(env_ids=env_ids)`.
4. Step through the chunk with `env_manager.take_action(current_actions, env_ids=env_ids)`. If any slot finishes early mid-chunk, drop it from `actions` and `env_ids` and update observations for the remaining active slots.

For `env_ids=[2, 0]`, `chunks[0][1]` is the second action for slot 2. If slot 0 finishes, the next step sends only slot 2's action. A single slot still returns `[[action_0, action_1]]`. A policy limited to one slot declares `max_num_envs = 1` and uses these same methods. All per-slot calls default `env_ids=None` to all slots.

`EVAL_ENV_TYPE=sim` selects RoboDojo or RoboTwin. See the [SDK adapter guide](../../third_party/robosandbox_api/adapters/README.md) for simulator checkouts and assets. The examiner first checks `ROBODOJO_ROOT` or `ROBOTWIN_ROOT`, then checks the parent of XPolicyLab for the benchmark configuration. This supports `<RoboDojo>/XPolicyLab/` and `<RoboTwin>/XPolicyLab/`. The SDK checkout's own simulator submodule is the last fallback. For standalone wheel installations, set the relevant root explicitly. RoboDojo steps all active slots together. RoboTwin has one slot.

### Join an existing episode

An external examiner can launch the following command from the XPolicyLab root with both packages installed. It must supply a short-lived `SessionAuth` JSON object through stdin and close the stream. Running the command alone waits for input. For a self-contained run, use `eval.sh` above.

```bash
python -m XPolicyLab.evaluation.runner --policy demo_policy
```

This template uses RoboSandbox sessions. See [AHA_WAM](../AHA_WAM/README.md) for an existing WebSocket deployment.
