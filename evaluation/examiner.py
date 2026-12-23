"""Local evaluation host. Run the simulator on the main thread and own scoring."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from dataclasses import asdict
import importlib
import json
import math
import os
from pathlib import Path
import secrets
import sys
import tempfile

import robosandbox_api
from robosandbox_api import ErrorCode, RpcEnvServer, SandboxError, ServerConfig, connect_rpc
from robosandbox_api.access import issue_token, revoke_token

from .managers import shared_label
from .recovery import RestartSimulator, launch_dojo
from .runner import load_config, policy_parser
from .trials import Trials, configure_dojo, lock_output_dir, package_version, publish_report
from .worker import _worker_env, evaluation_interrupts, policy_worker

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SDK_ROOT = Path(robosandbox_api.__file__).resolve().parents[2]


def _sdk_checkout_root() -> Path:
    """Locate the RoboSandbox_API checkout holding top-level adapters/ and demos/."""
    configured = os.getenv("ROBOSANDBOX_API_ROOT")
    candidates = [Path(configured).expanduser().resolve()] if configured else []
    candidates.extend([_PROJECT_ROOT / "third_party" / "robosandbox_api", _SDK_ROOT])
    for root in candidates:
        if (root / "adapters").is_dir() and (root / "demos").is_dir():
            return root
    raise FileNotFoundError(
        "RoboSandbox_API checkout with adapters/ and demos/ not found. "
        "Run `git submodule update --init third_party/robosandbox_api` or set ROBOSANDBOX_API_ROOT."
    )


def _import_sdk_module(module_name: str):
    sdk_root = str(_sdk_checkout_root())
    if sdk_root not in sys.path:
        sys.path.insert(0, sdk_root)
    return importlib.import_module(module_name)


def benchmark_root(benchmark):
    """Prefer the caller's choice, then a benchmark containing this checkout."""
    configured = os.getenv(f"{benchmark.upper()}_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    marker = {
        "RoboDojo": "env_cfg/sim/sim_config.yml",
        "RoboTwin": "env_cfg/task_config/_eval_step_limit.yml",
    }[benchmark]
    workspace = Path(__file__).resolve().parents[2]
    if (workspace / marker).is_file():
        return workspace
    # Standalone SDK checkouts can also carry pinned simulator submodules.
    return None


def make_environment(args):
    if args.mode == "debug":
        DemoSourceRobotEnv = _import_sdk_module("demos.provider.mock_robot").DemoSourceRobotEnv

        class DebugEnv(DemoSourceRobotEnv):
            """Label the SDK's synthetic two-arm fixture with the requested test case."""

            def capabilities(self):
                return {**super().capabilities(), "supports_depth": True}

            def _make_obs(self, idx):
                import numpy as np

                obs = super()._make_obs(idx)
                vision = obs["vision"]
                for side in ("left", "right"):
                    vision[f"cam_{side}_wrist"] = vision["cam_head"].copy()
                if getattr(args, "depth", False):
                    for camera in vision.values():
                        camera["depth"] = np.ones((24, 24), dtype=np.float32)
                return obs

            def _build_task_spec(self, task_name, env_cfg_type=None):
                env_cfg_type = _robot_key(env_cfg_type or "")
                if env_cfg_type not in ("arx_x5", "aloha_agilex"):
                    raise ValueError("Debug uses two 6-DOF arms (arx_x5 or aloha_agilex)")
                spec = super()._build_task_spec("align_blocks", env_cfg_type)
                spec.update(bench_name=args.benchmark, task_name=task_name,
                            env_cfg_type=env_cfg_type, instruction=f"Execute {task_name}")
                cameras = spec["metadata"]["camera_spec"]
                for side in ("left", "right"):
                    cameras[f"cam_{side}_wrist"] = {**cameras["cam_head"], "mount_link": f"{side}_wrist"}
                return spec

        return DebugEnv()

    if args.benchmark == "RoboDojo":
        RoboDojoEnv = _import_sdk_module("adapters.robodojo").RoboDojoEnv
        return RoboDojoEnv(repo_root=benchmark_root(args.benchmark), device_id=0, headless=True,
                           native_evaluation=True)
    if args.benchmark == "RoboTwin":
        RoboTwinEnv = _import_sdk_module("adapters.robotwin").RoboTwinEnv
        stop = getattr(args, "check_stop", None)

        def check_stop():
            # End the outstanding RPC cleanly. The outer signal handler
            # reports the original interrupt after the worker has exited.
            try:
                if stop is not None:
                    stop()
            except InterruptedError as exc:
                raise SandboxError(ErrorCode.STALE_EPISODE, str(exc),
                                   fault_owner="infra", retryable=False) from exc

        return RoboTwinEnv(repo_root=benchmark_root(args.benchmark),
                           task_config=os.getenv("ROBOTWIN_TASK_CONFIG", "demo_clean"),
                           native_evaluation=True, native_num_episodes=args.episodes,
                           check_stop=check_stop)
    raise ValueError(f"No simulator provider registered for {args.benchmark!r}")


def _robot_key(name):
    return name.casefold().replace("-", "_")


def _validate_session(session, args):
    specs = session["task_specs"]
    if not specs or len(specs) != session["num_envs"]:
        raise ValueError("Expected one task spec per slot")
    if args.num_envs is not None and len(specs) != args.num_envs:
        raise ValueError(f"Requested {args.num_envs} slots, provider returned {len(specs)}")
    benchmark = getattr(args, "benchmark", None)
    for slot, spec in enumerate(specs):
        if spec.get("task_name") != args.task:
            raise ValueError(f"Requested task {args.task!r}, slot {slot} resolved {spec.get('task_name')!r}")
        bench = spec.get("bench_name")
        if bench is not None and benchmark is not None and bench != benchmark:
            raise ValueError(f"Requested benchmark {benchmark!r}, slot {slot} resolved {bench!r}")
        # The SDK allows providers to omit both benchmark and profile labels.
        robot = spec.get("env_cfg_type")
        if robot is None:
            continue
        profile = robot
        if args.mode == "sim" and benchmark == "RoboTwin":
            profile = spec.get("metadata", {}).get("requested_profile", robot)
        if (not isinstance(robot, str) or not robot.strip() or not isinstance(profile, str)
                or _robot_key(profile) != _robot_key(args.robot)):
            raise ValueError(f"Requested robot {args.robot!r}, provider resolved {robot!r} in slot {slot}")
        if profile != robot:
            print(f"[ENV] RoboTwin profile={profile}, embodiment={robot}", flush=True)


def _model_identity(command):
    """Read the standard runner's selectors without recording arbitrary command arguments."""
    if "XPolicyLab.evaluation.runner" not in command and "--candidate" not in command:
        return None, None
    parser = policy_parser(metadata_only=True)
    try:
        model, _ = parser.parse_known_args(command)
    except argparse.ArgumentError:
        return None, None
    if model.policy and model.policy.isidentifier():
        config = _PROJECT_ROOT / "policy" / model.policy / "deploy.yml"
        if config.is_file():
            return model.policy, load_config(config, model.policy, model.checkpoint).get("ckpt_name")
    return model.policy, model.checkpoint


def _run_metadata(args, session):
    policy, checkpoint = _model_identity(args.command)
    specs = session["task_specs"]
    return {
        "benchmark": getattr(args, "benchmark", None) or shared_label(specs, "bench_name"),
        "task": args.task, "seed": args.seed, "profile": args.robot,
        "env_cfg_type": shared_label(specs, "env_cfg_type"),
        "policy_name": policy, "ckpt_name": checkpoint,
        "requested_num_envs": getattr(args, "requested_num_envs", args.num_envs),
        "num_envs": session["num_envs"], "requested_max_steps": args.max_steps,
        "max_steps_per_env": session.get("max_steps_per_env"),
        "xpolicylab_version": package_version("xpolicylab", _PROJECT_ROOT),
        "robosandbox_api_version": package_version("robosandbox-api", _SDK_ROOT),
    }


def _validated_scores(result, limits, *, dojo, ids, inactive=(), control=None):
    """Only a complete, finite result for every live trial may affect the mean."""
    # Keep the examiner compatible with SDK releases exposing only the public result.
    breakdown = result.get("reward_breakdown", ())
    if isinstance(breakdown, (list, tuple)):
        for slot, detail in enumerate(breakdown):
            if isinstance(detail, dict) and detail.get("terminal_reason") == "sim_crash":
                raise SandboxError(ErrorCode.SIMULATOR_CRASHED, f"finish reported sim_crash in slot {slot}")
    count = len(limits)
    padding = {i for i in range(count) if i >= len(ids) or (dojo and ids[i] is None)}
    for key in ("scores", "goal_success", "dones", "step_counts"):
        if not isinstance(result.get(key), (list, tuple)) or len(result[key]) != count:
            raise RuntimeError(f"Invalid evaluation result: expected {count} entries in {key}")
    if control is not None and any(control[key] != result[key] for key in ("dones", "step_counts")):
        raise RuntimeError("Invalid evaluation: finish disagrees with the last control step")
    summary = result.get("summary", {})
    if not isinstance(summary, dict):
        raise RuntimeError("Invalid evaluation summary")
    invalid = summary.get("invalid_env_ids", [])
    if not isinstance(invalid, list) or any(type(i) is not int or not 0 <= i < count for i in invalid):
        raise RuntimeError(f"Invalid evaluation exclusions: {invalid!r}")
    excluded = set(invalid)
    valid_count = summary.get("valid_count", count - len(excluded))
    if (len(excluded) != len(invalid) or not padding <= excluded
            or (not dojo and not excluded.issubset(inactive))
            or type(valid_count) is not int or valid_count != count - len(excluded)):
        raise RuntimeError(f"Invalid evaluation exclusions: {invalid!r}")

    scores = []
    for slot, limit in enumerate(limits):
        steps, score = result["step_counts"][slot], result["scores"][slot]
        if type(result["goal_success"][slot]) is not bool:
            raise RuntimeError(f"Invalid evaluation verdict for slot {slot}")
        if result["dones"][slot] is not True:
            raise RuntimeError(f"Invalid evaluation: unfinished slot {slot} after {steps} steps")
        expected = 0 if slot in inactive else limit
        if (type(steps) is not int or not 0 <= steps <= limit
                or (steps != expected and not (dojo and slot in excluded))):
            raise RuntimeError(f"Invalid evaluation step count for slot {slot}: {steps} (limit {limit})")
        if type(score) not in (float, int) or not math.isfinite(score):
            raise RuntimeError(f"Invalid evaluation score for slot {slot}: {score!r}")
        if slot not in excluded and slot not in inactive:
            scores.append(score)
    return scores


@contextmanager
def _expected_model_env(metadata):
    if not metadata.get("policy_name"):
        yield
        return
    token = _worker_env.set({
        "XPL_EXPECTED_MODEL": json.dumps([metadata["policy_name"], metadata["ckpt_name"]])
    })
    try:
        yield
    finally:
        _worker_env.reset(token)


def _run_grant(env, reset, run, number, timeout, sensors):
    auth = issue_token(env, ttl_s=timeout, sensors=sensors)
    try:
        payload = asdict(auth)
        if reset["seeds"]:
            payload["seeds"] = reset["seeds"]
        return run(payload, number)
    finally:
        revoke_token(env, auth.grant_id)


def _handle_physx(details, trials, layouts):
    if details.get("physx_fatal"):
        raise RestartSimulator("Fatal PhysX error")
    if "physx_broken_envs" not in details:
        raise RuntimeError("Missing provider confirmation for PhysX failure")
    trials.broken(layouts, details["physx_broken_envs"], details.get("unstable_envs", ()))
    print(f"[ENV] PhysX fault in slots {details['physx_broken_envs']}, replaying {trials.retry}", flush=True)


def _evaluate_trials(env, args, session, stop, provider=None):
    count = session["num_envs"]
    dojo = args.mode == "sim" and args.benchmark == "RoboDojo"
    twin = args.mode == "sim" and args.benchmark == "RoboTwin"
    recovery = getattr(args, "recovery_dir", None) if dojo else None
    target = getattr(args, "target", None) or args.episodes * count
    trials = Trials.resume(target, getattr(args, "available", None), recovery)
    trials.metadata = _run_metadata(args, session)
    if twin:
        settings = session["task_specs"][0].get("extensions", {})
        trials.metadata["task_config"] = settings.get("task_config")
        trials.metadata["eval_instruction"] = settings.get("eval_instruction")
    next_seed = 100000 * (1 + args.seed) if twin else args.seed
    options = {"stop": stop}
    if recovery:
        options["group_file"] = recovery / "policy.pid"
    # A simulator fault can consume a grant without consuming an episode.
    episodes = None if dojo or twin else args.episodes
    # Local SDKs can expose committed steps without transferring camera frames.
    status = None if episodes is None else getattr(provider, "control_status", env.get_obs)
    with _expected_model_env(trials.metadata), policy_worker(
        args.command, episodes, args.timeout_s, **options
    ) as run:
        while trials.remaining and (episodes is None or trials.rounds < episodes):
            if stop is not None:
                stop()
            inactive = set()
            if dojo:
                ids = trials.layouts(count)
                if not ids:
                    print(f"[ENV] Layouts exhausted after {len(trials.details)}/{target} valid trials", flush=True)
                    break
                layouts = ids + [None] * (count - len(ids))
                try:
                    reset = env.reset(seeds=[args.seed] * count, layout_ids=layouts)
                except SandboxError as exc:
                    if exc.code == ErrorCode.SIMULATOR_CRASHED:
                        fault = provider.consume_physx_error() if provider is not None else None
                        _handle_physx(fault or exc.details, trials, ids)
                    elif (exc.code == ErrorCode.RESET_FAILED
                          and exc.details.get("unstable_envs") == list(range(count))):
                        trials.skipped.extend(i for i in ids if i is not None)
                        print(f"[ENV] Skipped unstable layouts {ids}", flush=True)
                    else:
                        raise
                    trials.save(recovery)
                    continue
            else:
                reset = env.reset(seeds=list(range(next_seed, next_seed + count)))
                ids = reset["seeds"]
                if twin:
                    if len(ids) != 1 or type(ids[0]) is not int or ids[0] < next_seed:
                        raise RuntimeError("RoboTwin did not report a fresh accepted seed")
                    next_seed = ids[0] + 1
                else:
                    if ids and (len(ids) != count or any(type(seed) is not int for seed in ids)):
                        raise RuntimeError("Expected an empty seed list or one accepted seed per slot")
                    # Unreported seeds are unknown, not padding. Never send
                    # requested seeds to the policy as if they were accepted.
                    ids = ids or [None] * count
                    next_seed += count
                    # Only the examiner's pre-grant snapshot can establish that
                    # a zero-step slot was already inactive before policy control.
                    initial = status()["dones"]
                    if len(initial) != count or any(type(done) is not bool for done in initial):
                        raise RuntimeError("Invalid evaluation initial slot state")
                    inactive = {i for i, done in enumerate(initial) if done}

            limits = reset["max_steps_per_env"]
            if len(limits) != count or any(type(limit) is not int or limit < 1 for limit in limits):
                raise RuntimeError("Invalid evaluation limits for the reset batch")
            ack = _run_grant(env, reset, run, trials.rounds + 1, args.timeout_s, {"depth": getattr(args, "depth", False)})
            if stop is not None:
                stop()
            if ack is False:
                # Error details are intentionally hidden from restricted RPC
                # clients. Only the simulator can authorize discarding a trial.
                if twin and provider is not None and provider.consume_retry_seed() == ids[0]:
                    env.abort(reason="RoboTwin failed before the first action")
                    print(f"[ENV] Skipped RoboTwin seed {ids[0]} before first action", flush=True)
                    continue
                if dojo and provider is not None:
                    _handle_physx(provider.consume_physx_error() or {}, trials, ids)
                    env.abort(reason="PhysX failed during policy execution")
                    trials.save(recovery)
                    continue
                raise RuntimeError("Unconfirmed simulator error from policy")
            control = status() if status is not None else None
            try:
                result = env.finish()
            except SandboxError as exc:
                if not dojo or exc.code != ErrorCode.SIMULATOR_CRASHED:
                    raise
                _handle_physx(exc.details, trials, ids)
                env.abort(reason="PhysX failed during final checks")
                trials.save(recovery)
                continue
            accepted = _validated_scores(result, limits, dojo=dojo, ids=ids, inactive=inactive, control=control)
            trials.record(result, ids, accepted, dojo=dojo, limits=limits, inactive=inactive)
            trials.save(recovery)
            if dojo:
                invalid = result.get("summary", {}).get("invalid_env_ids", [])
                skipped = [ids[i] for i in invalid if i < len(ids) and ids[i] is not None]
                if skipped:
                    print(f"[ENV] Skipped unstable layouts {skipped}", flush=True)
            print(f"[ENV] Scores: {accepted}", flush=True)
    if not trials.details:
        raise RuntimeError("No valid evaluation trials")
    if stop is not None:
        stop()
    report = trials.report()
    if trials.rounds > 1 or args.mode == "sim":
        print(f"[ENV] {trials.rounds} rounds, {len(trials.details)} trials, "
              f"mean score={report['mean_score']:.6f}, success rate={report['success_rate']:.2%}", flush=True)
    return report


def examine(url, token, args, *, stop=None, provider=None):
    with connect_rpc(url, auth_token=token) as env:
        if stop is not None:
            stop()
        if args.num_envs is not None:
            limit = env.capabilities().get("max_slots")
            if limit is not None and args.num_envs > limit:
                raise ValueError(f"Requested {args.num_envs} slots exceeds provider max_slots={limit}")
        encoded = args.mode == "debug" and os.environ.get("DEBUG_OBS_ENCODED") == "1"
        encoding = "jpeg" if encoded else "raw"
        session = env.create_session(
            tasks=args.task, env_cfg_type=args.robot,
            sensors={"depth": getattr(args, "depth", False)},
            num_envs=args.num_envs, max_steps=args.max_steps, image_encoding=encoding,
            # Restricted SDK grants require fixed-length episodes so policy
            # code cannot infer success from an early termination signal.
            auto_reset=False, terminate_on_success=False,
        )
        try:
            _validate_session(session, args)
            print(f'[ENV] {args.mode} num_envs={session["num_envs"]} image_encoding={encoding}', flush=True)
            result = _evaluate_trials(env, args, session, stop, provider)
        except BaseException:
            # A dead GPU context can fail again while closing. Preserve the
            # cause, especially the supervisor's restart notification.
            with suppress(Exception):
                env.close_session()
            raise
        closed = env.close_session()
        if closed.get("ok") is not True:
            raise RuntimeError("Provider did not confirm session close")
        return result


def main(*, launch=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("debug", "sim"), required=True)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--robot", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--depth", action="store_true", help="Capture and grant camera depth to the policy")
    counts = parser.add_mutually_exclusive_group()
    counts.add_argument("--episodes", type=int, help="Number of rounds per requested slot")
    counts.add_argument("--eval-num", type=int, help="Total RoboDojo trials, capped by the native task limit")
    parser.add_argument("--recovery-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--timeout-s", type=float, default=3600, help="Policy timeout per round in seconds")
    parser.add_argument("--command", nargs=argparse.REMAINDER, required=True)
    args = parser.parse_args()
    args.requested_num_envs = args.num_envs
    sizes = (args.num_envs, args.max_steps, args.episodes, args.eval_num)
    if not args.command or any(n is not None and n < 1 for n in sizes):
        parser.error("Expected a policy command and positive slot, step and episode counts")
    if not math.isfinite(args.timeout_s) or args.timeout_s <= 0:
        parser.error("--timeout-s must be finite and positive")
    dojo = args.mode == "sim" and args.benchmark == "RoboDojo"
    if args.eval_num and not dojo:
        parser.error("--eval-num applies only to RoboDojo simulation")
    if args.episodes is None and not dojo:
        args.episodes = 100 if args.mode == "sim" and args.benchmark == "RoboTwin" else 1
    if launch and args.mode == "sim" and not args.recovery_dir:
        root = Path(os.environ.get("EVAL_RESULT_DIR", "eval_result")).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        args.output = Path(tempfile.mkdtemp(prefix=f"{Path(args.benchmark).name}-{Path(args.task).name}-", dir=root))
        print(f"[ENV] Results: {args.output}", flush=True)
        if dojo:
            return launch_dojo(sys.argv[1:], args.output)
    # Simulator libraries may inspect argv themselves.
    sys.argv = sys.argv[:1]
    token = secrets.token_urlsafe(32)
    server = None

    def request_stop():
        if server is not None:
            server.request_stop()

    with lock_output_dir(args.output):
        with evaluation_interrupts(request_stop) as stop, ThreadPoolExecutor(max_workers=1) as pool:
            args.check_stop = stop
            provider = make_environment(args)
            if dojo:
                configure_dojo(provider, args)
            stop()
            server = RpcEnvServer(provider, ServerConfig(host="127.0.0.1", port=0, auth_token=token))
            job = None

            def ready(url):
                nonlocal job
                job = pool.submit(examine, url, token, args, stop=stop, provider=provider)
                job.add_done_callback(lambda _: server.request_stop())

            try:
                server.serve_forever_main_thread(on_ready=ready, install_signal_handlers=False)
            except Exception:
                # Handler shutdown can fail after the examiner has already asked
                # for a fresh simulator. Propagate that decision through cleanup.
                if job is not None and job.done() and isinstance(job.exception(), RestartSimulator):
                    job.result()
                raise
            if job is None:
                raise RuntimeError("Environment server failed to start")
            report = job.result()
        if args.output is not None:
            publish_report(args.output, report)
    # The final notification is optional. Flush here so a closed log reader
    # cannot turn a successfully published result into exit 120 at shutdown.
    try:
        print("[MAIN] eval finished", flush=True)
    except (OSError, ValueError):
        # Prevent the interpreter from retrying a failed buffered write at exit.
        with suppress(OSError, ValueError, AttributeError):
            with open(os.devnull, "w") as sink:
                os.dup2(sink.fileno(), sys.stdout.fileno())


if __name__ == "__main__":
    try:
        main(launch=True)
    except RestartSimulator as exc:
        print(f"[ENV] {exc}", file=sys.stderr, flush=True)
        # The supervisor starts a clean process. Kit's atexit handlers may
        # hang if they try to release resources from a dead CUDA context.
        os._exit(99)
    except InterruptedError as exc:
        raise SystemExit(str(exc)) from None
