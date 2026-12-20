from XPolicyLab.evaluation import EnvManager, PolicyManager


def _validate_chunks(chunks, env_ids, env_manager):
    """Check every predicted field before sending the first step."""
    from robosandbox_api import check_action

    if not isinstance(chunks, (list, tuple)) or len(chunks) != len(env_ids):
        raise ValueError("Expected one action chunk per active slot")
    if any(not isinstance(chunk, (list, tuple)) or not chunk for chunk in chunks):
        raise ValueError("Every action chunk must be a nonempty sequence")
    horizon = len(chunks[0])
    if any(len(chunk) != horizon for chunk in chunks):
        raise ValueError("All action chunks must have the same length")
    for chunk in chunks:
        for action in chunk:
            checked = check_action(action, env_manager.action_spec)
            if env_manager.bench_name == "RoboTwin":
                if checked["left_arm"].keys() != checked["right_arm"].keys():
                    raise ValueError("RoboTwin requires both arms to use the same target field")
    return horizon


def eval_one_episode(env_manager: EnvManager, policy_manager: PolicyManager):
    policy_manager.reset()

    by_id = {}
    step = horizon = 0
    while not env_manager.is_done:
        env_ids = env_manager.active_env_ids
        if not env_ids:
            raise RuntimeError("Unfinished episode has no active slots")
        obs_list = env_manager.get_obs(env_ids=env_ids)["observations"]
        policy_manager.update_obs(obs_list, env_ids=env_ids)
        if step == horizon:
            chunks = policy_manager.get_action(env_ids=env_ids)
            horizon = _validate_chunks(chunks, env_ids, env_manager)
            by_id = dict(zip(env_ids, chunks, strict=True))
            step = 0
        elif any(idx not in by_id for idx in env_ids):
            raise RuntimeError("A new slot joined during an action chunk")

        # Slots can finish between predictions. Keep each sequence tied to its original ID.
        actions = [by_id[idx][step] for idx in env_ids]
        result = env_manager.take_action(actions, env_ids=env_ids)
        skipped = [idx for idx in env_ids if not result["executed"][idx]]
        if skipped:
            raise RuntimeError(f"Environment skipped actions for active slots {skipped}")
        step += 1
