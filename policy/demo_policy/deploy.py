from XPolicyLab.evaluation import EnvManager
from XPolicyLab.policy_template import ModelPolicy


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


def _update_obs(env_manager, policy_manager):
    env_ids = env_manager.active_env_ids
    if not env_ids:
        raise RuntimeError("Unfinished episode has no active slots")
    frame = env_manager.get_obs(env_ids=env_ids)
    counts = env_manager.step_counts
    if frame["step_counts"] != [counts[i] for i in env_ids] or any(frame["dones"]):
        raise RuntimeError("Observation does not match the active control step")
    policy_manager.update_obs(frame["observations"], env_ids=env_ids)
    return env_ids


def eval_one_episode(env_manager: EnvManager, policy_manager: ModelPolicy):
    policy_manager.prepare_case(env_manager.case_metadata())
    policy_manager.reset()

    while not env_manager.is_done:
        env_ids = _update_obs(env_manager, policy_manager)
        chunks = policy_manager.get_action(env_ids=env_ids)
        chunk_size = _validate_chunks(chunks, env_ids, env_manager)
        by_id = dict(zip(env_ids, chunks, strict=True))

        for action_idx in range(chunk_size):
            # Keep predictions tied to their original slots as other slots finish.
            actions = [by_id[idx][action_idx] for idx in env_ids]
            result = env_manager.take_action(actions, env_ids=env_ids)
            skipped = [idx for idx in env_ids if not result["executed"][idx]]
            if skipped:
                raise RuntimeError(f"Environment skipped actions for active slots {skipped}")

            if env_manager.is_done or action_idx + 1 == chunk_size:
                break

            env_ids = _update_obs(env_manager, policy_manager)
            if any(idx not in by_id for idx in env_ids):
                raise RuntimeError("A new slot joined during an action chunk")

    policy_manager.on_trial_end({})
