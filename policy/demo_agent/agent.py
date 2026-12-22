import base64
import json

from XPolicyLab.policy.demo_policy.deploy import _validate_chunks
from XPolicyLab.policy_template import BasePolicy
from XPolicyLab.utils.process_data import encode_image_bit


def function(name, description, **properties):
    return {
        "type": "function", "name": name, "description": description, "strict": False,
        "parameters": {
            "type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False,
        },
    }


TOOLS = [
    function("get_obs", "Read active slot IDs, instructions, robot states and RGB images."),
    function("take_action", "Execute one action per active slot in the order returned by get_obs.",
             actions={"type": "array", "items": {"type": "object"},
                      "description": "Each action maps every robot part to a target field and numeric array per action_spec."}),
    function("finish", "End the episode when all slots are done."),
]


def to_json(data):
    return json.dumps(data, default=lambda array: array.tolist(), allow_nan=False)


def get_obs(env_manager):
    ids = env_manager.active_env_ids
    frame = env_manager.get_obs(env_ids=ids)
    content = []
    for i, obs in zip(ids, frame["observations"], strict=True):
        state = {"env_id": i, "instruction": obs["instruction"], "state": obs["state"]}
        content.append({"type": "input_text", "text": to_json(state)})
        for name, camera in obs["vision"].items():
            if "color" in camera:
                jpeg = base64.b64encode(encode_image_bit(camera["color"])).decode("ascii")
                content.append({"type": "input_text", "text": f"Slot {i}, camera {name}"})
                content.append({"type": "input_image", "image_url": f"data:image/jpeg;base64,{jpeg}", "detail": "low"})
    return content


def take_action(env_manager, actions):
    ids = env_manager.active_env_ids
    _validate_chunks([[action] for action in actions], ids, env_manager)
    result = env_manager.take_action(actions, env_ids=ids)
    skipped = [i for i in ids if not result["executed"][i]]
    if skipped:
        raise RuntimeError(f"Environment skipped actions for active slots {skipped}")
    return to_json(result)


class Model:
    def __init__(self, name):
        from openai import OpenAI

        self.name = name
        self.client = OpenAI(max_retries=0)

    def __call__(self, messages):
        return self.client.responses.create(
            model=self.name, input=messages, tools=TOOLS, tool_choice="required",
            parallel_tool_calls=False, store=False,
        )


class Agent(BasePolicy):
    max_num_envs = None
    deployment_keys = {"policy_name", "ckpt_name", "max_agent_steps"}

    def __init__(self, policy_cfg):
        self.model = Model(policy_cfg["ckpt_name"])
        self.max_steps = policy_cfg["max_agent_steps"]
        self.tools = {}

    def reset(self):
        self.tools.clear()

    def close(self):
        self.reset()
        self.model.client.close()

    def run_turn(self, messages):
        step = 0
        while step < self.max_steps:
            response = self.model(messages)
            calls = [item for item in response.output if item.type == "function_call"]
            if len(calls) != 1:
                raise ValueError(f"Response {response.id}: expected one tool call, got {len(calls)}")
            call = calls[0]
            arguments = json.loads(call.arguments)
            result = self.tools[call.name](**arguments)
            if call.name == "finish":
                return result

            messages.extend(response.output)
            messages.append({"type": "function_call_output", "call_id": call.call_id, "output": result})
            step += 1
        return "max_steps"
