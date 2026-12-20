"""Restart a crashed RoboDojo simulator in a fresh process, like eval_policy.sh."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory

from .worker import evaluation_interrupts, terminate_orphan_group


class RestartSimulator(RuntimeError):
    """The native PhysX monitor reported an unusable GPU context."""


def supervise(command, *, attempts, directory):
    # Only the examiner can create the recovery files. Each invocation has a
    # fresh directory, so another launch never inherits these scores or PIDs.
    group_file = directory / "policy.pid"
    with evaluation_interrupts() as stop:
        for number in range(1, attempts + 1):
            stop()
            process = subprocess.Popen(command, start_new_session=True)
            try:
                while process.poll() is None:
                    if stop.signum is not None:
                        process.send_signal(stop.signum)
                        try:
                            process.wait(timeout=8)
                        except subprocess.TimeoutExpired:
                            process.kill()
                        break
                    try:
                        process.wait(timeout=0.2)
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                if process.poll() is None:
                    process.kill()
                code = process.wait()
                terminate_orphan_group(process.pid)
                # The native CUDA watchdog can call os._exit(99) with a
                # separate policy process group still holding GPU resources.
                if group_file.is_file():
                    pid = group_file.read_text().strip()
                    if pid:
                        terminate_orphan_group(int(pid))
                    group_file.unlink(missing_ok=True)
            stop()
            if code == 0:
                return
            if code not in (99, 134, 139, -signal.SIGABRT, -signal.SIGSEGV) or number == attempts:
                raise SystemExit(code if code > 0 else 128 - code)
            print(f"[ENV] PhysX exited with {code}, resuming attempt {number + 1}/{attempts}", flush=True)


def launch_dojo(argv, output):
    attempts = int(os.getenv("ROBODOJO_MAX_BASH_RETRIES", "10"))
    if attempts < 1:
        raise ValueError("ROBODOJO_MAX_BASH_RETRIES must be positive")
    with TemporaryDirectory(prefix="xpl-dojo-") as tmp:
        command = [sys.executable, "-m", "XPolicyLab.evaluation.examiner",
                   "--recovery-dir", tmp, "--output", str(output), *argv]
        directory = Path(tmp)
        try:
            supervise(command, attempts=attempts, directory=directory)
        finally:
            # Preserve completed batches even if retries are exhausted or the
            # user stops the run. Never publish an interrupted run as final.
            progress = directory / "progress.json"
            if progress.exists() and not (output / "_result.json").exists():
                shutil.copyfile(progress, output / "progress.json")
