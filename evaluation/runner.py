"""Drive one authorized episode at a time, reusing the model within a session."""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
from contextlib import ExitStack
from importlib import import_module
from pathlib import Path

import yaml

from .managers import EnvManager, PolicyManager


def load_config(path, policy_name, checkpoint=None):
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("policy_name") != policy_name:
        raise ValueError("policy_name must match its directory")
    if checkpoint is not None and checkpoint.strip().lower() not in ("", "null"):
        config["ckpt_name"] = checkpoint
    return config


class PolicyRunner:
    """One loaded policy, with a fresh environment link and reset for each trial."""

    def __init__(self, policy_name, ckpt_name=None):
        package = f"XPolicyLab.policy.{policy_name}"
        deploy = import_module(f"{package}.deploy")
        self.evaluate = deploy.eval_one_episode
        self.config = load_config(
            Path(deploy.__file__).with_name("deploy.yml"), policy_name, ckpt_name
        )
        self.model_class = import_module(f"{package}.model").Model
        self.policy = None

    def run(self, link, *, seeds=None):
        env = EnvManager(link, seeds=seeds)
        if self.policy is None:
            self.policy = PolicyManager(self.model_class, self.config, env)
        else:
            self.policy.bind_episode(env)
        model = self.policy.model
        case = {"task_name": env.task_name, "bench_name": env.bench_name}
        if env.seeds:
            case.update(seed=env.seeds[0], seeds=list(env.seeds))
        model.prepare_case(case)
        self.evaluate(env, self.policy)
        model.on_trial_end({})
        return env.step_counts

    def close(self):
        if self.policy is not None:
            self.policy.close()
            self.policy = None


def run_episode(link, policy_name, *, ckpt_name=None, seeds=None):
    """One-shot entry point for callers that already have a session link."""
    runner = PolicyRunner(policy_name, ckpt_name)
    try:
        return runner.run(link, seeds=seeds)
    finally:
        runner.close()


def main():
    from robosandbox_api import ErrorCode, SandboxError
    from robosandbox_api.access import SessionAuth, link_session

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--checkpoint")
    args = parser.parse_args()
    with ExitStack() as stack:
        # External examiners can still supply one SessionAuth JSON object on
        # stdin. The local multi-round launcher uses a private duplex channel
        # so model logs can never be mistaken for completion messages.
        fd = os.environ.pop("XPL_CONTROL_FD", None)
        channel = None
        if fd is None:
            requests = [json.load(sys.stdin)]
        else:
            channel = stack.enter_context(socket.socket(fileno=int(fd)))
            channel.set_inheritable(False)
            stream = stack.enter_context(channel.makefile("r", encoding="utf-8"))
            requests = map(json.loads, stream)

        runner = PolicyRunner(args.policy, args.checkpoint)
        stack.callback(runner.close)
        for data in requests:
            seeds = data.pop("seeds", None)
            try:
                with link_session(auth=SessionAuth(**data)) as link:
                    counts = runner.run(link, seeds=seeds)
            except SandboxError as exc:
                if channel is None or exc.code != ErrorCode.SIMULATOR_CRASHED:
                    raise
                # The examiner verifies the provider's private failure record.
                # A policy message alone can never discard a trial.
                channel.sendall(b"R")
                continue
            print(f"[POLICY] Control steps by slot: {counts}", flush=True)
            if channel is not None:
                channel.sendall(b"1")


if __name__ == "__main__":
    main()
