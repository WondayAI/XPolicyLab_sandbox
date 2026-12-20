<!-- Policy submission PR — see CONTRIBUTING.md for the full standard.
     For non-policy changes, delete the sections that do not apply. -->

## Policy
- Name / paper / upstream repo:
- Supported: bench_name=..., env_cfg_type=..., action_type=...
- Training support: full | eval-only (training release ETA: ...)

## Components
- [ ] install.sh (or upstream-native install, documented in the policy README)
- [ ] model.py (+ __init__.py)
- [ ] images: only decode_image_bit / encode_image_bit are supported (two byte formats → RGB), no channel swaps (see README)
- [ ] deploy.yml matches the workflow and policy_name matches the directory
- [ ] RoboSandbox uses one eval_one_episode(env_manager, policy_manager) loop in deploy.py and list-based update_obs and get_action
- [ ] Existing WebSocket adapters retain their policy-server entry points
- [ ] eval.sh and, for WebSocket, setup_eval_policy_server.sh + setup_eval_env_client.sh
- [ ] process_data.sh / train.sh (or eval-only, declared above)
- [ ] policy README with install / data / train / eval commands

## Testing
- [ ] bash -n + py_compile pass
- [ ] decode/encode grep: only decode_image_bit and encode_image_bit on XPolicyLab data
- [ ] EVAL_ENV_TYPE=debug closed loop passes (paste the log tail)
- [ ] Simulator eval: task=..., success=... (if available)

## Checkpoint (required for leaderboard evaluation)
<download script, Hugging Face or ModelScope preferred>

## Limitations / notes
...
