import json
import unittest
from unittest.mock import Mock, patch

import httpx
import numpy as np
from openai import OpenAI

from XPolicyLab.policy.demo_agent.agent import Agent
from XPolicyLab.policy.demo_agent.deploy import eval_one_episode


class DemoAgentTests(unittest.TestCase):
    def setUp(self):
        self.requests = []
        self.calls = []

        def respond(request):
            self.assertEqual(request.url.path, "/v1/responses")
            self.requests.append(json.loads(request.content))
            name, arguments = self.calls.pop(0)
            output = [] if name is None else [{
                "type": "function_call", "name": name, "arguments": arguments,
                "call_id": f"call_{len(self.requests)}", "id": f"fc_{len(self.requests)}",
            }]
            return httpx.Response(200, json={"id": "resp_test", "object": "response", "output": output})

        client = OpenAI(api_key="test", base_url="https://test.invalid/v1",
                        http_client=httpx.Client(transport=httpx.MockTransport(respond)))
        with patch("openai.OpenAI", return_value=client):
            self.agent = Agent({"ckpt_name": "test-model", "max_agent_steps": 3})
        self.addCleanup(self.agent.close)

    def test_observe_act_finish_over_responses_api(self):
        action = {"left_arm": {"joint_state": [0.25]}}
        self.calls = [("get_obs", "{}"), ("take_action", json.dumps({"actions": [action]})), ("finish", "{}")]
        env = Mock(instructions=("inactive", "move"), active_env_ids=[1], bench_name="RoboDojo",
                   action_spec={"left_arm": {"joint_state": {"shape": [1]}}})
        env.get_obs.return_value = {"observations": [{
            "instruction": "move left", "state": {"left_arm": {"joint_state": np.array([0.1])}},
            "vision": {"head": {"color": np.zeros((8, 8, 3), dtype=np.uint8)}},
        }]}
        env.take_action.return_value = {"executed": [False, True], "dones": [True, True]}
        self.assertEqual(eval_one_episode(env, self.agent), "finish")
        env.get_obs.assert_called_once_with(env_ids=[1])
        env.take_action.assert_called_once_with([action], env_ids=[1])
        first, second, third = self.requests
        self.assertEqual(first["model"], "test-model")
        self.assertEqual(first["tool_choice"], "required")
        self.assertFalse(first["parallel_tool_calls"])
        self.assertEqual([t["name"] for t in first["tools"]], ["get_obs", "take_action", "finish"])
        self.assertEqual(json.loads(first["input"][-1]["content"])["instructions"], {"1": "move"})
        call, result = second["input"][-2:]
        self.assertEqual(call["name"], "get_obs")
        self.assertEqual(result["call_id"], "call_1")
        self.assertEqual(json.loads(result["output"][0]["text"])["instruction"], "move left")
        self.assertTrue(result["output"][-1]["image_url"].startswith("data:image/jpeg;base64,"))
        self.assertEqual(third["input"][-1]["call_id"], "call_2")
        self.assertEqual(json.loads(third["input"][-1]["output"]), env.take_action.return_value)

    def test_repeated_reads_stop_at_step_limit(self):
        self.calls = [("get_obs", "{}")] * 3
        observe = Mock(return_value="frame")
        self.agent.tools = {"get_obs": observe}
        self.assertEqual(self.agent.run_turn([]), "max_steps")
        self.assertEqual(observe.call_count, 3)
        self.assertEqual(len(self.requests), 3)

    def test_immediate_finish_executes_tool(self):
        self.calls = [("finish", "{}")]
        finish = Mock(return_value="done")
        self.agent.tools = {"finish": finish}
        self.assertEqual(self.agent.run_turn([]), "done")
        finish.assert_called_once_with()

    def test_invalid_model_output_never_executes_an_action(self):
        action = Mock()
        self.agent.tools = {"take_action": action}
        self.calls = [(None, ""), ("take_action", "{")]
        with self.assertRaisesRegex(ValueError, "resp_test.*got 0"):
            self.agent.run_turn([])
        with self.assertRaises(json.JSONDecodeError):
            self.agent.run_turn([])
        action.assert_not_called()
