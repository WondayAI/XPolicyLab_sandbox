class ModelTemplate:
    """
    Base template for a policy/model class.
    策略/模型类的基础模板。

    This template defines the minimal interface required for:
    该模板定义了一个模型在以下场景中常用的最小接口：
    1. loading or building a model
       加载或构建模型
    2. updating observations from the environment
       接收并更新环境观测
    3. generating actions
       生成动作
    4. resetting internal states between episodes
       在每个 episode 之间重置内部状态

    Notes / 说明:
    - You should override the methods in your own subclass or implementation.
      你应该在自己的子类或具体实现中重写这些方法。
    - `self.model` can be a neural network, a planner, or any policy object.
      `self.model` 可以是神经网络、规划器，或者任意策略对象。
    """

    # RoboSandbox defaults to one slot. Set a positive limit, or None after
    # verifying that each active robot has independent history and actions.
    # 默认只支持单环境。确认各槽位状态独立后，可声明并行上限或用 None 表示无限制。
    max_num_envs = 1

    RED = "\033[31m"
    RESET = "\033[0m"

    def __init__(self):
        """
        Initialize the template model.
        初始化模板模型。

        Attributes / 属性:
            self.model:
                The actual model/policy object.
                实际的模型/策略对象。
        """
        self.model = None

    def _error_msg(self, msg: str) -> str:
        return f"{self.RED}[ERROR] {msg}{self.RESET}"

    def update_obs(self, obs_list):
        """Update one observation per active slot, including for a single slot.

        Each observation contains its original env_idx and decoded RGB images.
        The optional extra_info.detailed_instruction provides the full task
        and public scoring description alongside the current instruction.

        单环境和多环境都传入列表。每条观测包含原始槽号 env_idx 和 RGB 图像。
        可选的 extra_info.detailed_instruction 提供完整任务描述与公开评分说明。
        """
        raise NotImplementedError(
            self._error_msg("update_obs() must be implemented by the user.")
        )

    def get_action(self, env_ids=None):
        """Return chunks[i][step] for env_ids[i], preserving request order.

        Defaults to all active/buffered slots when env_ids is None. All chunks
        must have the same positive length. A single environment still returns
        a list containing one action chunk.

        返回与 env_ids 同序的动作序列列表；env_ids 为 None 时默认全部槽位。
        各槽的动作序列等长且非空，即使只请求一个环境，也需要保留外层列表。
        """
        raise NotImplementedError(
            self._error_msg("get_action() must be implemented by the user.")
        )

    def reset(self):
        """
        Reset the internal state of the model at the start of a new episode.
        在新 episode 开始时重置模型内部状态。
        """
        pass

    def prepare_case(self, case_meta=None):
        """
        Optional hook called before an action case starts.
        在 action case 开始前调用的 hook。
        """
        pass

    def on_trial_end(self, result=None):
        """
        Optional hook called after a trial finishes.
        在单次 trial 结束后调用的 hook。
        """
        pass
