# Codex_Harness

**Contributor:** WondayAI | **Paper:** Not applicable | **arXiv:** Not applicable | **Original code:** this directory

[Codex](https://github.com/openai/codex) controls the robot through five tools that mirror the Sandbox API. It plans its own trajectories from images and robot state. There are no weights to download and nothing is trained. Codex decides when it observes and acts, so the policy is an `Agent(BasePolicy)` with its own loop, like [demo_agent](../demo_agent/README.md), and has no `update_obs` or `get_action`. It drives one environment slot. It takes the robot's parts and action fields from the environment, so it holds no code for a particular task, robot or benchmark. It has been run on the mock robot and on RoboDojo with `arx_x5`, not yet on RoboTwin.

Shared argument meanings, checkpoint naming and `EVAL_ENV_TYPE` are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

```text
evaluation/examiner.py                 this policy                                  Codex
resets the episode, issues a grant ──► deploy.py gives the episode to the tools ──► get_doc, get_robot_description,
                                       agent.py runs one Codex turn                 get_obs, take_action, finish
scores the episode                 ◄── deploy.py holds still to the last step
```

## Installation

You need Python 3.10+, the Codex CLI (tested with 0.178.0) and a Codex login or an API key. `install.sh` installs XPolicyLab and the pinned SDK into the active Python environment. The simulator needs its own environment, as described for [demo_policy](../demo_policy/README.md#installation).

```bash
git submodule update --init third_party/robosandbox_api
npm install -g @openai/codex
codex login        # or use an API key, see "Codex and model access"
cd policy/Codex_Harness
bash install.sh
```

## Data Processing

Not applicable. The policy uses no dataset.

## Training

Not applicable. The policy is evaluation-only.

## Evaluation

```bash
cd policy/Codex_Harness
bash eval.sh <bench_name> <task_name> <model> <env_cfg_type> <seed> \
  <policy_gpu_id> <env_gpu_id> <policy_conda_env> <eval_env_conda_env>
```

The third argument is the Codex model. `null` keeps the `ckpt_name` of [deploy.yml](deploy.yml). Start with the mock robot, which needs no simulator or GPU:

```bash
EVAL_ENV_TYPE=debug bash eval.sh RoboDojo stack_bowls null arx_x5 0 0 0 current current
```

```text
[ENV] debug num_envs=1 image_encoding=raw
[codex] record in eval_result/Codex_Harness/stack_bowls-20261223T061055Z-k644hpav
[codex] stop=episode_ended steps=3/4 tokens=15455 tool_calls=5 agent_s=18.6
[POLICY] Control steps by slot: [4]
[ENV] Scores: [1.0]
[MAIN] eval finished
```

The mock's score is the share of the step budget that was used, so it only shows that the loop works. The next command plays one RoboDojo trial. `EVAL_NUM` sets the number of trials.

```bash
ROBODOJO_ROOT=/path/to/RoboDojo EVAL_NUM=1 EVAL_TIMEOUT_S=7200 \
  bash eval.sh RoboDojo stack_bowls null arx_x5 0 0 0 current RoboDojo
```

- **Time.** `time_limit_s` in `deploy.yml` limits Codex's own time per episode. `EVAL_TIMEOUT_S` limits the whole round, simulation included, and stops the evaluation when it is exceeded. Keep it well above `time_limit_s`.
- **Early finish.** The examiner scores an episode only after its whole step budget. When Codex calls `finish`, stops or runs out of time, the robot holds still for the remaining steps. The grippers keep their last targets.
- **Failures.** Codex repeats a failed model request a few times. When it gives up, which at a rate limit it does at once, the policy asks it to go on with the same conversation, `retries` times and `retry_wait_s` seconds apart. After that, or when the time runs out while the model does not answer, the policy exits with an error and the evaluation stops. Such an episode is not scored.
- **Slots.** Leave `NUM_ENVS` unset or set it to 1.

## Tools

| Tool | What Codex gets |
| --- | --- |
| `get_doc()` | The task, the control rate and step budget, and every state, camera and action field with its shape, unit and frame. |
| `get_robot_description()` | The robot's parts, joints and links. |
| `get_obs(cameras)` | RGB images of the chosen cameras, by default all, and the robot state. Does not advance the simulation. |
| `take_action(waypoints, get_obs)` | Runs a list of waypoints. Each has an `action`, `{part: {field: [numbers]}}`, and the `steps` for which it is held. Returns the state after the last step, and images if `get_obs` is given. |
| `finish(status, summary)` | Ends Codex's turn with `done` or `give_up`. |

The environment's controller moves the robot toward each waypoint. The harness does not interpolate or plan. `take_action` behaves as follows:

- Codex gives only what changes. A gripper that is left out keeps the last target it was sent, also in later calls, so it does not drop what it holds. Any other part stays where it is.
- `arrival` in the result compares each target with the reading after the last step, because an environment may skip a target that it cannot reach. A gripper reading that `get_doc` calls `commanded` only repeats the target and does not show whether the gripper holds something.
- All waypoints are checked before the first one is sent. A mistake goes back to Codex as an error and nothing moves. If the environment refuses a waypoint, the result names it, and the later ones are not sent.

Codex sees nothing else: no score, success flag, seed or simulator state.

## Codex and model access

`auth` in `deploy.yml` selects one of two ways:

| `auth` | Settings | Before the run |
| --- | --- | --- |
| `subscription` | `auth_file`, by default the login of `codex login` | `codex login` |
| `api_key` | `api_base`, a Responses API, and `api_key_env`, the variable that holds the key | `export OPENAI_API_KEY=...` |

With both, the model has to be one that `codex debug models` lists. The key is only read from the environment. It is in no command line, file or record. Each episode starts a fresh Codex with a private home, so your own skills, MCP servers and settings do not affect it. [codex_config.toml](codex_config.toml) switches off Codex's shell, web search and other tools, the plugins of the login's account and usage reports.

**What the model reads.** Only this policy's instructions (`INSTRUCTIONS` in [tools.py](tools.py)), the five tools, the environment's task and the tool results. Codex's own system prompt is replaced. Its notes about its sandbox, directory and date are switched off, and so is the summary it would write when a conversation gets long. A conversation that outgrows the model's context window therefore ends the turn, and the episode is scored as it stands. This was checked on the requests that Codex 0.178.0 sends. Check them again after an update of Codex, because a new version may add texts.

## Configuration

[deploy.yml](deploy.yml) holds every setting with its value and an explanation. An unknown or missing key stops the run before the first step. The examiner chooses the task, seed, step budget and sensors.

## Records

Each episode gets a folder in `record_dir`, by default `eval_result/Codex_Harness/`. The report and Codex's `rollout-*.jsonl` are written when the turn ends, and a forced stop leaves no report. Everything else is written while the episode runs.

| File | Content |
| --- | --- |
| `transcript.md` | The episode for reading: what Codex said, each tool call with its result, and the images. |
| `report.json` | Codex version, model, settings, stop reason, tokens, steps and times. [agent.py](agent.py) and the end of [app_server.py](app_server.py) explain each key. |
| `calls.jsonl`, `NNN_*.jpg`, `001_get_doc.md` | Every tool call with its full result and the images Codex saw. |
| `codex_messages.jsonl`, `rollout-*.jsonl` | Every message exchanged with Codex, and Codex's own record of the thread. |
| `codex_setup.json`, `codex_stderr.log` | The command and model entry that Codex ran with, and its log. |

The score is not here. In a simulation the examiner writes it to `_result.json` in its own folder under `EVAL_RESULT_DIR`. A RoboDojo run that ends early leaves the finished trials in `progress.json` there. `round` in a report counts the episodes that this process played. It matches the order of the trials unless the examiner replays one after a simulator failure. Set `narrate: true` to have Codex say what it sees and intends before each tool call.

`codex_messages.jsonl` and `rollout-*.jsonl` can contain account identifiers. Check them before you share a record.

## Files

```text
Codex_Harness/
├── deploy.py          the control loop: one Codex turn, then hold still to the last step
├── agent.py           Agent: checks the settings, runs the turn, writes report.json
├── tools.py           the five tools on EnvManager
├── app_server.py      starts Codex and exchanges messages with it
├── record.py          writes calls.jsonl, the images and transcript.md
├── settings.py        reads and checks deploy.yml
├── deploy.yml         the settings
├── codex_config.toml  Codex's own settings
├── eval.sh            starts an evaluation
└── install.sh         installs the Python packages and checks for Codex
```

The policy imports the SDK only through [`XPolicyLab.sandbox_api`](../../sandbox_api.py) and reaches the environment only through `EnvManager`.
