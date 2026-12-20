"""Bound the lifetime of the local policy process and its subprocesses."""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
from contextlib import contextmanager, suppress
from time import monotonic


def _terminate_group(process):
    # A model can spawn GPU workers. Reap the group even if the leader exits first.
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    with suppress(subprocess.TimeoutExpired):
        process.wait(timeout=2)
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()


@contextmanager
def policy_worker(command, episodes, timeout_s):
    """Yield a blocking send-and-wait call for each authorized episode."""
    host, child = socket.socketpair()
    with host, child:
        multi = episodes > 1
        env = os.environ.copy()
        env.pop("XPL_CONTROL_FD", None)
        if multi:
            env["XPL_CONTROL_FD"] = str(child.fileno())
        process = subprocess.Popen(
            command, start_new_session=True, env=env,
            stdin=subprocess.DEVNULL if multi else child,
            pass_fds=(child.fileno(),) if multi else (),
        )
        child.close()
        completed = False

        def run(payload, round_number):
            nonlocal completed
            deadline = monotonic() + timeout_s
            host.settimeout(timeout_s)
            try:
                host.sendall((json.dumps(payload) + "\n").encode())
                if multi:
                    host.settimeout(max(0.001, deadline - monotonic()))
                    if host.recv(1) != b"1":
                        raise RuntimeError(f"Policy exited before completing round {round_number}")
                if round_number == episodes:
                    # EOF also releases a single-shot runner waiting on json.load.
                    host.shutdown(socket.SHUT_WR)
                    code = process.wait(timeout=max(0, deadline - monotonic()))
                    if code:
                        raise subprocess.CalledProcessError(code, command)
                    completed = True
            except (TimeoutError, subprocess.TimeoutExpired) as exc:
                raise TimeoutError(
                    f"Policy exceeded {timeout_s:g}s in round {round_number}"
                ) from exc

        try:
            yield run
        finally:
            # A failed leader can leave children holding the control socket.
            if not completed:
                _terminate_group(process)
