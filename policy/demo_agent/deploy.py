from functools import partial

from XPolicyLab.evaluation import EnvManager

from .agent import Agent, get_obs, take_action, to_json


def eval_one_episode(env_manager: EnvManager, agent: Agent):
    agent.reset()
    instructions = env_manager.instructions
    messages = [{"role": "system", "content": (
        "Control the robots using the tools. Observe before acting. Follow each slot's instruction. "
        "For each arm choose one supported target field, using the same field on both arms. "
        "Keep acting on active slots until all dones are true, then call finish."
    )}, {"role": "user", "content": to_json({
        "instructions": {i: instructions[i] for i in env_manager.active_env_ids},
        "action_spec": env_manager.action_spec,
    })}]

    agent.tools = {
        "get_obs": partial(get_obs, env_manager),
        "take_action": partial(take_action, env_manager),
        "finish": lambda: "finish",
    }
    return agent.run_turn(messages)
