"""Process-level checks for the examiner's local policy worker."""

import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import unittest
from unittest.mock import patch

from XPolicyLab.evaluation import worker


_REUSABLE = """
import json, os, socket, sys
channel = socket.socket(fileno=int(os.environ["XPL_CONTROL_FD"]))
with channel.makefile("r") as stream:
    received = []
    for line in stream:
        received.append(json.loads(line)["round"])
        channel.sendall(b"1")
assert received == [1, 2, 3], received
sys.exit(int(sys.argv[1]))
"""


class EvalWorkerTests(unittest.TestCase):
    def test_exit_does_not_depend_on_socket_half_close(self):
        # Reproduce a lost EOF wakeup on a socket that stays open after SHUT_WR.
        command = [sys.executable, "-B", "-c", _REUSABLE, "0"]
        for rounds in (3, None):
            with self.subTest(rounds=rounds), patch.object(socket.socket, "shutdown", lambda *_: None):
                with worker.policy_worker(command, rounds, 2) as run:
                    for index in range(1, 4):
                        run({"round": index}, index)

    def test_variable_number_of_rounds_waits_for_model_close(self):
        for code in (0, 7):
            with self.subTest(code=code):
                command = [sys.executable, "-B", "-c", _REUSABLE, str(code)]
                completed = []
                try:
                    with worker.policy_worker(command, None, 5) as run:
                        for index in range(1, 4):
                            run({"round": index}, index)
                            completed.append(index)
                except subprocess.CalledProcessError as exc:
                    self.assertEqual(exc.returncode, code)
                else:
                    self.assertEqual(code, 0)
                self.assertEqual(completed, [1, 2, 3])

    def test_failed_leader_with_worker_holding_control_socket(self):
        command = [sys.executable, "-B", "-c", """
import os, subprocess, sys
fd = int(os.environ["XPL_CONTROL_FD"])
os.read(fd, 4096)
subprocess.Popen([sys.executable, "-B", "-c", "import time; time.sleep(12)"], pass_fds=(fd,))
sys.exit(3)
"""]
        with self.assertRaisesRegex(RuntimeError, "before completing round 1"):
            with worker.policy_worker(command, 2, 5) as run:
                run({"round": 1}, 1)

    def test_interrupt_unblocks_pending_rpc_and_restores_handlers(self):
        rpc_released = threading.Event()
        previous = signal.getsignal(signal.SIGINT)
        with self.assertRaisesRegex(InterruptedError, "SIGINT"):
            with worker.evaluation_interrupts(rpc_released.set):
                self.assertNotEqual(signal.getsignal(signal.SIGINT), previous)
                signal.raise_signal(signal.SIGINT)
                # The controller cannot poll for cancellation during a blocking RPC.
                rpc_released.wait(4)
        self.assertTrue(rpc_released.is_set())
        self.assertEqual(signal.getsignal(signal.SIGINT), previous)

    @unittest.skipUnless(
        (Path(__file__).resolve().parents[1] / "third_party/robosandbox_api/demos/provider/mock_robot.py").is_file(),
        "Initialize the RoboSandbox SDK submodule",
    )
    def test_interrupts_release_examiners_policy_group(self):
        # Keep the real SDK dispatcher and signals inside an isolated examiner.
        script = """
import os, signal, subprocess, sys, time
if "XPL_CONTROL_FD" in os.environ:
    stream = os.fdopen(int(os.environ["XPL_CONTROL_FD"]))
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
else:
    stream = sys.stdin
assert stream.readline()
# A surviving descendant holds stdout open, so communicate() would time out.
subprocess.Popen([sys.executable, "-B", "-c", "import time; time.sleep(25)"])
print("worker-pid", os.getpid(), flush=True)
os.kill(os.getppid(), int(sys.argv[1]))
time.sleep(25)
"""
        for signum, episodes in ((signal.SIGINT, 1), (signal.SIGTERM, 2)):
            with self.subTest(signum=signum, episodes=episodes):
                outcome = subprocess.run(
                    [sys.executable, "-B", "-m", "XPolicyLab.evaluation.examiner",
                     "--mode", "debug", "--benchmark", "RoboDojo", "--task", "align_blocks",
                     "--robot", "arx_x5", "--seed", "7", "--episodes", str(episodes),
                     "--command", sys.executable, "-B", "-c", script, str(int(signum))],
                    capture_output=True, timeout=15, text=True,
                )
                self.assertNotEqual(outcome.returncode, 0)
                self.assertIn(signum.name, outcome.stderr)
                self.assertNotIn("[ENV] Scores", outcome.stdout)
                self.assertNotIn("eval finished", outcome.stdout)
                pid = outcome.stdout.split("worker-pid ")[1].splitlines()[0]
                with self.assertRaises(ProcessLookupError):
                    os.kill(int(pid), 0)
