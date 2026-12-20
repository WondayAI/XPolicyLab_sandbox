from XPolicyLab.evaluation import EnvManager, PolicyManager


def eval_one_episode(env_manager: EnvManager, policy_manager: PolicyManager):
    policy_manager.reset()

    while not env_manager.is_done:
        env_ids = env_manager.active_env_ids
        if not env_ids:
            break
        obs_list = env_manager.get_obs(env_ids=env_ids)["observations"]
        policy_manager.update_obs(obs_list, env_ids=env_ids)
        actions = policy_manager.get_action(env_ids=env_ids)

        chunk_size = len(actions[0])
        for action_idx in range(chunk_size):
            current_actions = [env_actions[action_idx] for env_actions in actions]
            env_manager.take_action(current_actions, env_ids=env_ids)

            if env_manager.is_done or action_idx + 1 == chunk_size:
                break

            running = set(env_manager.active_env_ids)
            active = [i for i, env_id in enumerate(env_ids) if env_id in running]
            actions = [actions[i] for i in active]
            env_ids = [env_ids[i] for i in active]
            if not env_ids:
                break
            obs_list = env_manager.get_obs(env_ids=env_ids)["observations"]
            policy_manager.update_obs(obs_list, env_ids=env_ids)
