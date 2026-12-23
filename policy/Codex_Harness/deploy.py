from XPolicyLab.evaluation import EnvManager

from .agent import Agent
from .tools import SandboxTools


def eval_one_episode(env_manager: EnvManager, agent: Agent):
    """Codex observes and acts through its tools, for as many steps as it chooses."""
    agent.reset()
    tools = SandboxTools(env_manager, agent.settings)
    agent.run_turn(tools)
    # The examiner scores an episode only after its whole step budget.
    tools.hold_to_end()
