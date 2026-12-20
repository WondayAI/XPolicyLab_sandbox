"""Local evaluation host. Run the simulator on the main thread and own scoring."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import importlib
import math
import os
from pathlib import Path
import secrets
import sys

import robosandbox_api
from robosandbox_api import ErrorCode, RpcEnvServer, SandboxError, ServerConfig, connect_rpc
from robosandbox_api.access import issue_token, revoke_token

from .worker import evaluation_interrupts, policy_worker


def _sdk_checkout_root() -> Path:
    """Locate the RoboSandbox_API checkout holding top-level adapters/ and demos/."""
    configured = os.getenv("ROBOSANDBOX_API_ROOT")
    candidates = [Path(configured).expanduser().resolve()] if configured else []
    candidates.extend([
        Path(__file__).resolve().parents[1] / "third_party" / "robosandbox_api",
        Path(robosandbox_api.__file__).resolve().parents[2],
    ])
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

            def _build_task_spec(self, task_name, env_cfg_type=None):
                env_cfg_type = _robot_key(env_cfg_type or "")
                if env_cfg_type not in ("arx_x5", "aloha_agilex"):
                    raise ValueError("Debug uses two 6-DOF arms (arx_x5 or aloha_agilex)")
                spec = super()._build_task_spec("align_blocks", env_cfg_type)
                spec.update(bench_name=args.benchmark, task_name=task_name,
                            env_cfg_type=env_cfg_type, instruction=f"Execute {task_name}")
                return spec

        return DebugEnv()

    if args.benchmark == "RoboDojo":
        RoboDojoEnv = _import_sdk_module("adapters.robodojo").RoboDojoEnv
        return RoboDojoEnv(repo_root=benchmark_root(args.benchmark), device_id=0, headless=True)
    if args.benchmark == "RoboTwin":
        RoboTwinEnv = _import_sdk_module("adapters.robotwin").RoboTwinEnv
        return RoboTwinEnv(repo_root=benchmark_root(args.benchmark),
                           task_config=os.getenv("ROBOTWIN_TASK_CONFIG", "demo_clean"),
                           native_evaluation=True, native_num_episodes=args.episodes)
    raise ValueError(f"No simulator provider registered for {args.benchmark!r}")


def _robot_key(name):
    return name.casefold().replace("-", "_")


def _validated_scores(result, limits, *, dojo, scheduled):
    """Only a complete, finite result for every live trial may affect the mean."""
    count = len(limits)
    for key in ("scores", "dones", "step_counts"):
        if not isinstance(result.get(key), (list, tuple)) or len(result[key]) != count:
            raise RuntimeError(f"Invalid evaluation result: expected {count} entries in {key}")
    summary = result.get("summary", {})
    invalid = summary.get("invalid_env_ids", [])
    if (
        not isinstance(invalid, list)
        or (invalid and not dojo)
        or any(type(i) is not int or not 0 <= i < count for i in invalid)
        or len(set(invalid)) != len(invalid)
        or not set(range(scheduled, count)).issubset(invalid)
        or summary.get("valid_count", count - len(invalid)) != count - len(invalid)
    ):
        raise RuntimeError(f"Invalid evaluation exclusions: {invalid!r}")

    scores = []
    for slot, limit in enumerate(limits):
        steps, score = result["step_counts"][slot], result["scores"][slot]
        if result["dones"][slot] is not True:
            raise RuntimeError(f"Invalid evaluation: unfinished slot {slot} after {steps} steps")
        if type(steps) is not int or not 0 <= steps <= limit or (not steps and slot not in invalid):
            raise RuntimeError(f"Invalid evaluation step count for slot {slot}: {steps} (limit {limit})")
        if type(score) not in (float, int) or not math.isfinite(score):
            raise RuntimeError(f"Invalid evaluation score for slot {slot}: {score!r}")
        if slot not in invalid:
            scores.append(score)
    return scores


def _evaluate_trials(env, args, count, stop):
    dojo = args.mode == "sim" and args.benchmark == "RoboDojo"
    twin = args.mode == "sim" and args.benchmark == "RoboTwin"
    target = args.episodes * count
    scores = []
    rounds = 0
    # Official RoboTwin evaluation starts in the selected seed block. The
    # expert may reject multiple candidates before each accepted scene.
    next_seed = 100000 * (1 + args.seed) if twin else args.seed
    next_layout = 0
    # A dropped RoboDojo scene can require extra grants on the same model.
    with policy_worker(args.command, None if dojo else args.episodes, args.timeout_s, stop=stop) as run:
        while len(scores) < target:
            if stop is not None:
                stop()
            scheduled = min(count, target - len(scores))
            if dojo:
                layouts = list(range(next_layout, next_layout + scheduled)) + [None] * (count - scheduled)
                next_layout += scheduled
                try:
                    reset = env.reset(seeds=[args.seed] * count, layout_ids=layouts)
                except SandboxError as exc:
                    # A wholly unstable batch cannot start an episode. The
                    # native layout index is finite. Exhaustion or missing
                    # assets must propagate instead of retrying indefinitely.
                    if (
                        exc.code != ErrorCode.RESET_FAILED
                        or exc.details.get("unstable_envs") != list(range(count))
                    ):
                        raise
                    print(f"[ENV] Skipped unstable layouts {layouts[:scheduled]}", flush=True)
                    continue
            else:
                reset = env.reset(seeds=list(range(next_seed, next_seed + count)))
                if twin:
                    if len(reset["seeds"]) != 1 or reset["seeds"][0] < next_seed:
                        raise RuntimeError("RoboTwin did not report a fresh accepted seed")
                    next_seed = reset["seeds"][0] + 1
                else:
                    next_seed += count

            limits = reset["max_steps_per_env"]
            if len(limits) != count or any(type(limit) is not int or limit < 1 for limit in limits):
                raise RuntimeError("Invalid evaluation limits for the reset batch")
            rounds += 1
            auth = issue_token(env, ttl_s=args.timeout_s)
            try:
                payload = asdict(auth)
                if reset["seeds"]:
                    payload["seeds"] = reset["seeds"]
                run(payload, rounds)
            finally:
                revoke_token(env, auth.grant_id)
            result = env.finish()
            if stop is not None:
                stop()
            accepted = _validated_scores(result, limits, dojo=dojo, scheduled=scheduled)
            if dojo:
                invalid = result.get("summary", {}).get("invalid_env_ids", [])
                skipped = [layouts[i] for i in invalid if i < scheduled]
                if skipped:
                    print(f"[ENV] Skipped unstable layouts {skipped}", flush=True)
            scores.extend(accepted)
            print(f"[ENV] Scores: {accepted}", flush=True)
    if rounds > 1:
        print(f"[ENV] {rounds} rounds, {len(scores)} trials, mean score={sum(scores)/len(scores):.6f}")


def examine(url, token, args, *, stop=None):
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
            num_envs=args.num_envs, max_steps=args.max_steps, image_encoding=encoding,
            # Restricted SDK grants require fixed-length episodes so policy
            # code cannot infer success from an early termination signal.
            auto_reset=False, terminate_on_success=False,
        )
        try:
            # A provider may silently fall back to its default robot for an
            # unknown config. Reject that run before reset or policy startup.
            for spec in session["task_specs"]:
                robot = spec.get("env_cfg_type")
                if not robot or _robot_key(robot) != _robot_key(args.robot):
                    raise ValueError(f"Requested robot {args.robot!r}, provider resolved {robot!r}")
            print(f'[ENV] {args.mode} num_envs={session["num_envs"]} image_encoding={encoding}', flush=True)
            _evaluate_trials(env, args, session["num_envs"], stop)
        finally:
            env.close_session()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("debug", "sim"), required=True)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--robot", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--episodes", type=int, default=1, help="Number of reset rounds per slot")
    parser.add_argument("--timeout-s", type=float, default=3600, help="Policy timeout per round in seconds")
    parser.add_argument("--command", nargs=argparse.REMAINDER, required=True)
    args = parser.parse_args()
    if not args.command or any(n is not None and n < 1 for n in (args.num_envs, args.max_steps, args.episodes)):
        parser.error("Expected a policy command and positive slot, step and episode counts")
    if not math.isfinite(args.timeout_s) or args.timeout_s <= 0:
        parser.error("--timeout-s must be finite and positive")
    # Simulator libraries may inspect argv themselves.
    sys.argv = sys.argv[:1]
    token = secrets.token_urlsafe(32)
    provider = make_environment(args)
    if args.mode == "sim" and args.benchmark == "RoboDojo" and args.num_envs and args.task.endswith("_random"):
        limit = provider.num_envs_limit(args.task, args.robot)
        if args.num_envs > limit:
            print(f"[ENV] {args.task} num_envs capped {args.num_envs} -> {limit}", flush=True)
            args.num_envs = limit
    server = RpcEnvServer(provider, ServerConfig(host="127.0.0.1", port=0, auth_token=token))

    # SDK dispatches simulator calls on the main thread. The controller is the
    # only client with full access and forwards one short-lived grant per reset.
    with evaluation_interrupts(server.request_stop) as stop, ThreadPoolExecutor(max_workers=1) as pool:
        job = None

        def ready(url):
            nonlocal job
            job = pool.submit(examine, url, token, args, stop=stop)
            job.add_done_callback(lambda _: server.request_stop())

        server.serve_forever_main_thread(on_ready=ready, install_signal_handlers=False)
        if job is None:
            raise RuntimeError("Environment server failed to start")
        job.result()
    print("[MAIN] eval finished")


if __name__ == "__main__":
    try:
        main()
    except InterruptedError as exc:
        raise SystemExit(str(exc)) from None
