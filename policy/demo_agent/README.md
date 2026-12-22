# demo_agent

`Agent` is the policy. It combines a model client with a tool loop in [agent.py](agent.py).

- `Model.__call__(messages)` sends the conversation and three function definitions to the OpenAI Responses API. It requests one tool call and returns the full response.
- `Agent.run_turn(messages)` finds the `function_call`, parses its JSON arguments and executes the bound Python function. It appends the model output and a `function_call_output` with the matching `call_id` to `messages` before requesting the next decision. The model can repeat a tool or call `finish` immediately.
- [deploy.py](deploy.py) starts a fresh conversation with the active instructions and action spec, binds `get_obs` and `take_action` from [agent.py](agent.py) to the current `env_manager` with `functools.partial`, and calls `run_turn` once per episode. The runner reuses the model client across episodes.

| Tool | Result |
| --- | --- |
| `get_obs()` | Current slot IDs, instructions, robot states and labeled RGB camera images. |
| `take_action(actions)` | Execute one model-supplied action per active slot in observation order. Return step counts, execution flags and completion flags. |
| `finish()` | End the turn without advancing the environment. |

`max_agent_steps` in [deploy.yml](deploy.yml) limits model calls per episode, including observations and `finish`. The default is 32. The examiner rejects incomplete trials if the agent finishes early or runs out of steps.

## Run

Initialize the SDK submodule as described in [demo_policy](../demo_policy/README.md). From `policy/demo_agent`, install the dependencies and set `OPENAI_API_KEY` in the policy environment. `OPENAI_BASE_URL` can point to a compatible Responses API endpoint supporting image tool outputs. The fourth argument overrides the `ckpt_name` model ID. Use `null` to keep `gpt-4.1-mini`.

```bash
bash install.sh
EVAL_ENV_TYPE=debug NUM_ENVS=1 EVAL_MAX_STEPS=4 \
  bash eval.sh RoboDojo stack_bowls null arx_x5 0 0 0 current current
```

Debug runs use a simulated robot and still call the configured model. Requests include instructions, robot state and camera images. Each request sends the conversation so far and can incur API charges. For an offline test, run `python -m unittest discover -s tests -p 'test_demo_agent.py'` from the repository root. It uses the SDK with a mock HTTP transport.
