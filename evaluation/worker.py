"""Bound the lifetime of the local policy process and its subprocesses."""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import threading
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from time import monotonic, sleep

_worker_env: ContextVar[dict[str, str] | None] = ContextVar("_worker_env", default=None)


class _Stop:
    signum = None
    terminate = None

    def __call__(self):
        if self.signum is not None:
            raise InterruptedError(f"Evaluation interrupted by {signal.Signals(self.signum).name}")

    def notify(self, signum, frame):
        # Do not take locks, wait for a process or run RPCs in the signal handler.
        self.signum = signum


@contextmanager
def evaluation_interrupts(request_stop=None):
    """Forward interrupts to the private policy process group during local runs."""
    stop = _Stop()
    done = threading.Event()
    signals = (signal.SIGINT, signal.SIGTERM)

    def watch():
        # A native simulator call may delay Python's main-thread signal handler.
        # The wakeup fd still lets this thread act while the simulator releases the GIL.
        while data := reader.recv(1):
            if data[0] not in signals:
                continue
            stop.signum = data[0]
            terminate = stop.terminate
            if terminate is not None:
                terminate()
            # Give the examiner a chance to revoke the grant and close the session.
            # If it is blocked on an RPC, close the server to wake its client.
            if request_stop is not None and not done.wait(1):
                request_stop()
            return

    reader, writer = socket.socketpair()
    with reader, writer:
        writer.setblocking(False)
        previous = {sig: signal.signal(sig, stop.notify) for sig in signals}
        old_fd = signal.set_wakeup_fd(writer.fileno())
        watcher = threading.Thread(target=watch, name="evaluation-interrupt", daemon=True)
        watcher.start()
        try:
            yield stop
        finally:
            done.set()
            signal.set_wakeup_fd(old_fd)
            for sig, handler in previous.items():
                signal.signal(sig, handler)
            writer.shutdown(socket.SHUT_WR)
            watcher.join(timeout=3)
            stop()


def _terminate_group(process):
    terminate_orphan_group(process.pid, leader=process)
    process.wait()


def terminate_orphan_group(pgid, *, leader=None):
    # A model can spawn GPU workers. Reap the group even if the leader exits first.
    if pgid <= 1 or pgid == os.getpgrp():
        raise ValueError("Expected a private policy process group")
    deadline = monotonic() + 2
    with suppress(ProcessLookupError):
        os.killpg(pgid, signal.SIGTERM)
        if leader is not None:
            with suppress(subprocess.TimeoutExpired):
                leader.wait(timeout=2)
        # Allow the same grace period for children. On macOS a dying group
        # can briefly be visible to killpg but have no signalable members.
        while monotonic() < deadline:
            with suppress(PermissionError):
                os.killpg(pgid, 0)
            sleep(0.05)
        os.killpg(pgid, signal.SIGKILL)


@contextmanager
def policy_worker(command, episodes, timeout_s, *, stop=None, group_file=None):
    """Run one policy. With episodes=None the examiner decides when to stop."""
    if stop is not None:
        stop()
    host, child = socket.socketpair()
    with host, child:
        multi = episodes is None or episodes > 1
        env = os.environ.copy()
        env.pop("XPL_CONTROL_FD", None)
        env.pop("XPL_EXPECTED_MODEL", None)
        if extra := _worker_env.get():
            env.update(extra)
        if multi:
            env["XPL_CONTROL_FD"] = str(child.fileno())
        process = subprocess.Popen(
            command, start_new_session=True, env=env,
            stdin=subprocess.DEVNULL if multi else child,
            pass_fds=(child.fileno(),) if multi else (),
        )
        child.close()
        lock = threading.Lock()
        closed = False

        def terminate():
            nonlocal closed
            with lock:
                if not closed:
                    _terminate_group(process)
                    closed = True

        def finish(deadline):
            # All replies have been read. A half-close can leave the runner
            # asleep in recv() on macOS while we wait for it to exit.
            host.close()
            code = process.wait(timeout=max(0, deadline - monotonic()))
            terminate()  # A successful leader can also leave GPU workers behind.
            if code:
                raise subprocess.CalledProcessError(code, command)

        def receive_ack(deadline):
            # A failed leader can leave children holding the control socket.
            while True:
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise TimeoutError
                host.settimeout(min(0.25, remaining))
                try:
                    return host.recv(1)
                except ConnectionResetError:
                    return b""
                except TimeoutError:
                    if process.poll() is not None:
                        return b""

        def run(payload, round_number):
            if stop is not None:
                stop()
            deadline = monotonic() + timeout_s
            host.settimeout(timeout_s)
            try:
                try:
                    host.sendall((json.dumps(payload) + "\n").encode())
                except (BrokenPipeError, ConnectionResetError) as exc:
                    if not multi and round_number == episodes:
                        finish(deadline)
                    raise RuntimeError(f"Policy exited before completing round {round_number}") from exc
                if multi:
                    ack = receive_ack(deadline)
                    if ack == b"R" and episodes is None:
                        return False
                    if ack != b"1":
                        raise RuntimeError(f"Policy exited before completing round {round_number}")
                if round_number == episodes:
                    finish(deadline)
                return True
            except (TimeoutError, subprocess.TimeoutExpired) as exc:
                terminate()  # Reap before the examiner attempts any further RPCs.
                exiting = multi and isinstance(exc, subprocess.TimeoutExpired)
                phase = "during shutdown" if exiting else f"in round {round_number}"
                raise TimeoutError(f"Policy exceeded {timeout_s:g}s {phase}") from exc
            except BaseException:
                terminate()
                raise

        try:
            if group_file is not None:
                group_file.write_text(str(process.pid))
            if stop is not None:
                stop.terminate = terminate
                stop()
            yield run
            if episodes is None:
                try:
                    finish(monotonic() + timeout_s)
                except subprocess.TimeoutExpired as exc:
                    raise TimeoutError(f"Policy exceeded {timeout_s:g}s during shutdown") from exc
        finally:
            terminate()
            if group_file is not None:
                group_file.unlink(missing_ok=True)
            if stop is not None:
                stop.terminate = None
