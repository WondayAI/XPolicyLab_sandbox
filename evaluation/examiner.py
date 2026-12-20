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
from robosandbox_api import RpcEnvServer, ServerConfig, connect_rpc
from robosandbox_api.access import issue_token, revoke_token

from .worker import policy_worker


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

            def describe_task(self, task_name, env_cfg_type=None, *, action_type=None):
                if env_cfg_type not in ("arx_x5", "aloha_agilex"):
                    raise ValueError("Debug uses two 6-DOF arms (arx_x5 or aloha_agilex)")
                spec = super().describe_task("align_blocks", env_cfg_type, action_type=action_type)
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
                           task_config=os.getenv("ROBOTWIN_TASK_CONFIG", "demo_clean"))
    raise ValueError(f"No simulator provider registered for {args.benchmark!r}")


def examine(url, token, args):
    with connect_rpc(url, auth_token=token) as env:
        if args.num_envs is not None:
            limit = env.capabilities().get("max_slots")
            if limit is not None and args.num_envs > limit:
                raise ValueError(f"Requested {args.num_envs} slots exceeds provider max_slots={limit}")
        encoded = args.mode == "debug" and os.environ.get("DEBUG_OBS_ENCODED") == "1"
        encoding = "jpeg" if encoded else "raw"
        session = env.create_session(
            tasks=args.task, env_cfg_type=args.robot, action_type=args.action_type,
            num_envs=args.num_envs, max_steps=args.max_steps, image_encoding=encoding,
            auto_reset=False, terminate_on_success=False,
        )
        try:
            # A provider may silently fall back to its default robot for an
            # unknown config. Reject that run before reset or policy startup.
            for spec in session["task_specs"]:
                robot = spec.get("env_cfg_type")
                if not robot or robot.replace("-", "_") != args.robot.replace("-", "_"):
                    raise ValueError(f"Requested robot {args.robot!r}, provider resolved {robot!r}")
            print(f'[ENV] {args.mode} num_envs={session["num_envs"]} image_encoding={encoding}', flush=True)
            count = session["num_envs"]
            scores = []
            with policy_worker(args.command, args.episodes, args.timeout_s) as run:
                for index in range(args.episodes):
                    start = args.seed + index * count
                    reset = env.reset(seeds=list(range(start, start + count)))
                    auth = issue_token(env, ttl_s=args.timeout_s)
                    try:
                        payload = asdict(auth)
                        # Seed sharing is limited to trusted local evaluation.
                        if reset["seeds"]:
                            payload["seeds"] = reset["seeds"]
                        run(payload, index + 1)
                    finally:
                        revoke_token(env, auth.grant_id)
                    result = env.finish()
                    scores.extend(result["scores"])
                    print(f'[ENV] Scores: {result["scores"]}', flush=True)
            if args.episodes > 1:
                print(f"[ENV] {args.episodes} rounds, {len(scores)} trials, mean score={sum(scores)/len(scores):.6f}")
        finally:
            env.close_session()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("debug", "sim"), required=True)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--robot", required=True)
    parser.add_argument("--action-type", choices=("joint", "ee"), required=True)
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
    server = RpcEnvServer(make_environment(args), ServerConfig(host="127.0.0.1", port=0, auth_token=token))

    # SDK dispatches simulator calls on the main thread. The controller is the
    # only client with full access and forwards one short-lived grant per reset.
    with ThreadPoolExecutor(max_workers=1) as pool:
        job = None

        def ready(url):
            nonlocal job
            job = pool.submit(examine, url, token, args)
            job.add_done_callback(lambda _: server.request_stop())

        server.serve_forever_main_thread(on_ready=ready)
        if job is None:
            raise RuntimeError("Environment server failed to start")
        job.result()
    print("[MAIN] eval finished")


if __name__ == "__main__":
    main()
