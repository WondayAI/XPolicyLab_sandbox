# Migrating a Policy to RoboSandbox

[Reference adapter](../policy/demo_policy/README.md) · [SDK loop](../third_party/robosandbox_api/demos/consumer/evaluation/demo_policy.py) · [Migration prompt](#policy-migration-prompt)

## Architecture & Contract

The [examiner](examiner.py) creates a RoboSandbox session and launches one [runner](runner.py). Each round resets the environment and issues a short-lived grant; the runner initializes the package’s `Policy` once per session and passes it to `deploy.eval_one_episode` each round. The [shared model loop](model_loop.py) calls `prepare_case` before reset and `on_trial_end` after a successful round. Keep model weights in `__init__` and clear per-slot state in `reset()`.

| Boundary | Contract |
| --- | --- |
| [`EnvManager`](managers.py) | Wraps `SessionLink`: exposes `num_envs`, `task_specs`, `active_env_ids`, `step_counts`, `is_done`, `get_robot_description(slot=0)`, `get_doc()`, `get_obs(env_ids=None)`, `take_action(actions, env_ids=None)`, `take_action_chunk(action_chunks, env_ids=None)`, and `cancel_chunk(env_ids=None)`. Only the examiner resets or scores. |
| [`ModelPolicy`](../policy_template.py) | `update_obs(obs_list, env_ids=None)` receives observations in slot order. `get_action(env_ids=None)` returns `chunks[i][step]` for `env_ids[i]`. |
| [`deploy.py`](../policy/demo_policy/deploy.py) | Single entry point `eval_one_episode(env_manager, policy_manager)` calling `policy_manager.reset()` and stepping active `env_ids` through each predicted chunk. Works identically for 1 or N slots. |
| [SDK actions](../third_party/robosandbox_api/docs/base-env-api.md#take_action) | All per-slot calls default `env_ids=None` to all slots. When passing `env_ids`, `observations[i]` and `actions[i]` correspond to `env_ids[i]`, while `take_action` results stay in session order. |

For each arm, supply exactly one supported target field. A joint target goes in `action["left_arm"]["joint_state"]` and a pose goes in `action["left_arm"]["ee_pose"]`. The gripper uses `action["left_ee"]["joint_state"]` in both cases. The launcher accepts nine positional arguments. Set `action_type` and `checkpoint_seed` in `deploy.yml`. Use [policy_io](../utils/policy_io.py) for checkpoint dimensions and nested robot observations and actions. Set `EVAL_DEPTH=1` to request depth for models that require it.

## Verification Checklist

1. Run the [CPU reference checks](../policy/demo_policy/README.md#evaluation), then repeat with the target policy's model, checkpoint, and launcher.
2. Verify single-slot (`NUM_ENVS=1`), multi-slot (`NUM_ENVS=2+` if supported), `DEBUG_OBS_ENCODED=1`, a slot finishing mid-chunk, and `EVAL_EPISODES=2` (weights loaded once, per-slot state reset).
3. A single-slot policy must declare `max_num_envs = 1` and reject `NUM_ENVS > 1` before inference.

## Policy migration prompt

```text
请将 XPolicyLab/policy/<POLICY> 迁移到由模型调用环境的 RoboSandbox 评测流程。
范围限于这个 policy、它的文档和针对它的测试。保留上游推理、训练、数据转换、
归一化、相机顺序和 checkpoint 解析语义。不要批量改其他 policy 或环境实现。

1. 参考 policy/demo_policy、evaluation/ 和 third_party/robosandbox_api/docs/consumer-guide.md。
2. eval.sh 复用 scripts/run_eval.sh，依次接收 bench_name、task_name、ckpt_name、env_cfg_type、
   seed、policy_gpu_id、env_gpu_id、policy_conda_env、eval_env_conda_env。deploy.yml 只保留 policy_name 和模型参数。
   任务、机器人、并行数和规格由会话提供。按需在策略内部解析历史 checkpoint 名称。
3. deploy.py 只保留唯一入口 eval_one_episode(env_manager, policy_manager)，开头调用
   policy_manager.reset()。预测后先校验完整动作序列，再按原始槽位 ID 逐步执行并检查 executed。
   每步刷新活动槽位和观测，不保留任何 *_batch 函数。
4. Model 继承 ModelPolicy，在包中导出为 Policy。实现 reset()、update_obs(obs_list, env_ids=None)、
   get_action(env_ids=None)。单环境同样使用列表，按 env_ids 维护槽位状态。仅支持单槽时声明 max_num_envs = 1，多槽验证通过后设置上限或 None。
5. 用 get_robot_action_dim_info(model_cfg["robot_description"], action_spec=..., state_spec=...)
   读取机械臂与夹爪维度。action_dim(action_spec) 返回默认维度，实际维度用
   len(flatten_action(action, action_spec))。每条嵌套动作按规格选择 joint_state 或 ee_pose。
6. 跑静态检查和 debug 闭环（覆盖关节和位姿字段、DEBUG_OBS_ENCODED=1、提前结束和 EVAL_EPISODES=2），
   更新目标 README。
```
