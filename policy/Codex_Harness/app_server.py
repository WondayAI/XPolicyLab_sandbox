"""Run one Codex turn through ``codex app-server`` with the caller's tools.

Codex runs as a child process that speaks JSON lines on stdio. The caller's
tools are declared as dynamic tools; every call Codex makes is answered by the
caller's ``call``. Token usage is read from Codex's own usage notifications.
Codex reaches the model with a Codex login or with an API's address and key
(``Settings.auth``). It gets a private home that holds at most the login, and
the settings file (``codex_config.toml``) switches off its own tools, so the
dynamic tools are all it can use. The whole rollout is kept: every message exchanged
with Codex, Codex's own record of the thread, its setup and its log. Standard
library only.
"""

from __future__ import annotations

import base64
import json
import os
import queue
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from .settings import Settings


class Tools(Protocol):
    """What ``run_turn`` needs from the caller."""

    specs: list[dict[str, Any]]
    """Dynamic tool definitions: ``name``, ``description``, ``inputSchema``."""

    ended: bool
    """True once the episode is over; Codex is then stopped."""

    def call(self, name: str, arguments: Any) -> tuple[dict[str, Any] | str, dict[str, bytes]]:
        """Run one tool call and return its data or text and its JPEG images by name."""


class ToolError(Exception):
    """A tool call raised. ``report`` holds the usage so far; the cause is the original error."""

    def __init__(self, report: dict[str, Any]) -> None:
        super().__init__(report.get("error"))
        self.report = report


class AppServer:
    """A ``codex app-server`` process spoken to over JSON lines on stdio.

    Every message in either direction is appended to ``codex_messages.jsonl``
    in ``record`` as it is sent or read, and Codex's log goes to
    ``codex_stderr.log`` there. A writer thread feeds Codex's input, so a
    Codex that stops reading cannot hold the caller past its deadline.

    Codex stays in the policy's process group, which the examiner stops as a
    whole when a policy exceeds its time.
    """

    def __init__(self, command: list[str], env: dict[str, str], cwd: str, record: Path) -> None:
        self._transcript = (record / "codex_messages.jsonl").open("a", encoding="utf-8")
        self._stderr = (record / "codex_stderr.log").open("ab")
        self._lock = threading.Lock()
        try:
            self._process = subprocess.Popen(
                [*command, "app-server", "--strict-config", "--listen", "stdio://"],
                cwd=cwd,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._stderr,
                text=True,
            )
        except BaseException:
            self._transcript.close()
            self._stderr.close()
            raise
        self._incoming: queue.Queue[dict | None] = queue.Queue()
        self._outgoing: queue.Queue[str | None] = queue.Queue()
        self._set_aside: list[dict] = []
        self._next_id = 0
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        threading.Thread(target=self._write, daemon=True).start()

    def _read(self) -> None:
        try:
            with self._process.stdout as lines:
                for line in lines:
                    try:
                        message = json.loads(line)
                    except json.JSONDecodeError:
                        self._note("codex", raw=line.rstrip("\n"))
                        continue
                    self._note("codex", message=message)
                    if isinstance(message, dict):
                        self._incoming.put(message)
        finally:
            self._incoming.put(None)  # tells the waiting side that Codex is gone

    def _note(self, sender: str, **content: Any) -> None:
        """Append one message to the transcript, with the time and its sender."""
        time_utc = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        line = json.dumps({"time": time_utc, "from": sender, **content}, ensure_ascii=False)
        with self._lock:
            if not self._transcript.closed:
                self._transcript.write(line + "\n")
                self._transcript.flush()

    def _write(self) -> None:
        """Write queued lines to Codex in order, then close its input."""
        try:
            while (line := self._outgoing.get()) is not None:
                self._process.stdin.write(line)
                self._process.stdin.flush()
        except OSError:  # Codex is gone; the reader reports that it stopped
            pass
        finally:
            try:
                self._process.stdin.close()
            except OSError:
                pass

    def send(self, message: dict) -> None:
        self._note("harness", message=message)
        self._outgoing.put(json.dumps(message) + "\n")

    def _next(self, deadline: float) -> dict:
        try:
            message = self._incoming.get(timeout=max(deadline - time.monotonic(), 0.0))
        except queue.Empty:
            raise TimeoutError("Codex did not answer in time") from None
        if message is None:
            raise RuntimeError("Codex app-server stopped")
        return message

    def request(self, method: str, params: dict, deadline: float) -> dict:
        """Send a request and return its result, keeping other messages for ``receive``."""
        self._next_id += 1
        request_id = self._next_id
        self.send({"id": request_id, "method": method, "params": params})
        while True:
            message = self._next(deadline)
            if message.get("id") == request_id and "method" not in message:
                if message.get("error") is not None:
                    raise RuntimeError(f"{method}: {message['error']}")
                return message["result"]
            self._set_aside.append(message)

    def receive(self, deadline: float) -> dict:
        """Return the next notification or request from Codex."""
        if time.monotonic() >= deadline:
            raise TimeoutError("The time limit was reached")
        if self._set_aside:
            return self._set_aside.pop(0)
        return self._next(deadline)

    def close(self, wait_s: float) -> None:
        """Let Codex exit by closing its input. After ``wait_s`` it is terminated, then killed.

        Codex's launcher may run it as a child, to which it can pass on a
        termination but not a kill.
        """
        self._outgoing.put(None)  # the writer closes Codex's input after the queued lines
        for stop in (self._process.terminate, self._process.kill):
            try:
                self._process.wait(timeout=wait_s)
                break
            except subprocess.TimeoutExpired:
                stop()
        self._process.wait()
        self._reader.join(timeout=wait_s)  # its last messages belong in the record
        with self._lock:
            self._transcript.close()
        self._stderr.close()


def codex_overrides(path: Path) -> list[str]:
    """The ``key=value`` settings of a Codex settings file, one per line.

    Blank lines and lines starting with ``#`` are skipped. Each setting is passed
    to Codex with ``-c``.
    """
    overrides = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, equals, value = (part.strip() for part in line.partition("="))
        if not (key and equals and value):
            raise ValueError(f"{path}:{number}: expected one `key = value` setting per line")
        overrides.append(f"{key}={value}")
    return overrides


def codex_switches(settings: Settings) -> list[str]:
    """The ``key=value`` settings Codex runs with: the settings file's, then the model access.

    With ``auth = "subscription"`` Codex signs in with ``auth_file``. With
    ``auth = "api_key"`` it calls the Responses API at ``api_base`` as its model
    provider and reads the key from the variable ``api_key_env`` itself, so the
    key is in no command line, file or record. Raises ValueError for a
    malformed settings file, a missing login file or an empty key variable.
    """
    switches = codex_overrides(settings.codex_config)
    if settings.auth == "subscription":
        if not settings.auth_file.is_file():
            raise ValueError(f"No Codex login at {settings.auth_file}; run `codex login`")
        return switches
    if not os.environ.get(settings.api_key_env):
        raise ValueError(f"The environment variable {settings.api_key_env} holds no API key")
    provider = {
        "name": "api",
        "base_url": settings.api_base,
        "env_key": settings.api_key_env,
        "wire_api": "responses",
    }
    return [
        *switches,
        'model_provider="api"',
        *(f"model_providers.api.{key}={json.dumps(value)}" for key, value in provider.items()),
    ]


def _private_codex(
    root: Path, settings: Settings, switches: list[str]
) -> tuple[list[str], dict[str, str], dict[str, Any]]:
    """Return the command, environment and model entry of a Codex that sees only its access.

    Codex reads skills, MCP servers and other settings from its home and from
    ``$HOME``; both are empty directories under ``root``. With ``auth =
    "subscription"`` the login file is linked into its home, not copied, so a
    token refresh updates the operator's own file. The model's catalog entry
    is rewritten so that Codex offers the dynamic tools directly rather than
    through its JavaScript tool, and leaves out the tools that it enables per
    model: sub-agents, patches, tool search, messages to the user and a clock.
    Without a context window in the entry Codex never replaces the conversation
    by a summary, for which it would add prompts of its own. A conversation that
    outgrows the model then ends the turn.
    """
    codex_home, user_home = root / "codex", root / "home"
    codex_home.mkdir()
    user_home.mkdir()
    if settings.auth == "subscription":
        (codex_home / "auth.json").symlink_to(settings.auth_file.resolve())
    env = {**os.environ, "CODEX_HOME": str(codex_home), "HOME": str(user_home)}
    command = [settings.codex_bin, *(arg for item in switches for arg in ("-c", item))]
    try:
        listed = subprocess.run(
            [*command, "debug", "models"],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=settings.time_limit_s,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("codex debug models did not finish in time") from error
    if listed.returncode != 0:
        raise RuntimeError(
            f"codex debug models exited with {listed.returncode}: {listed.stderr[-2000:]}"
        )
    try:
        models = json.loads(listed.stdout)["models"]
    except (ValueError, KeyError) as error:
        raise RuntimeError("codex debug models printed no model list") from error
    entry = next((m for m in models if m.get("slug") == settings.model), None)
    if entry is None:
        slugs = ", ".join(str(m.get("slug")) for m in models)
        raise RuntimeError(f"Codex has no model {settings.model!r}: {slugs}")
    entry.update(
        tool_mode=None,
        multi_agent_version=None,
        apply_patch_tool_type=None,
        experimental_supported_tools=[],
        supports_search_tool=False,
        include_skills_usage_instructions=False,
        include_apps_usage_instructions=False,
        include_plugin_usage_instructions=False,
        context_window=None,
        max_context_window=None,
        auto_compact_token_limit=None,
    )
    catalog = root / "models.json"
    catalog.write_text(json.dumps({"models": models}), encoding="utf-8")
    return [*command, "-c", f"model_catalog_json={json.dumps(str(catalog))}"], env, entry


@contextmanager
def _terminated_as_exit() -> Iterator[None]:
    """Turn the examiner's SIGTERM into SystemExit, so that a forced stop is cleaned up too."""

    def leave(signum: int, frame: Any) -> None:
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, leave)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def _keep_rollouts(codex_home: Path, record: Path) -> None:
    """Copy the rollout files in which Codex recorded its threads into ``record``."""
    for path in sorted(codex_home.rglob("rollout-*.jsonl")):
        shutil.copyfile(path, record / path.name)


def _content_items(data: dict[str, Any] | str, images: dict[str, bytes]) -> dict:
    """Return a tool result in the shape Codex expects, with each image after its name."""
    text = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
    items = [{"type": "inputText", "text": text}]
    for name, image in images.items():
        items.append({"type": "inputText", "text": f"Image from {name}:"})
        encoded = base64.b64encode(image).decode("ascii")
        items.append({"type": "inputImage", "imageUrl": f"data:image/jpeg;base64,{encoded}"})
    success = isinstance(data, str) or data.get("error") is None
    return {"success": success, "contentItems": items}


def run_turn(
    tools: Tools, task: str, settings: Settings, *, instructions: str, record: Path,
    said: Callable[[str, str], None] = lambda kind, text: None,
) -> dict[str, Any]:
    """Let Codex work on ``task`` with ``tools`` and return what it did and used.

    Codex runs ``settings.model`` at ``settings.effort`` and reaches it as
    ``codex_switches`` sets up; a problem there raises ValueError or OSError
    before Codex starts. The turn ends when the episode is over
    (``tools.ended``), when Codex stops by itself, when the agent's own time
    reaches ``settings.time_limit_s``, when the conversation outgrows the
    model's context window, or when Codex fails. Time spent inside tool calls
    is not the agent's time. Once the episode is over, Codex has
    ``settings.end_wait_s`` to report the usage of its last request. A report
    with the token usage Codex reported so far, each count summed over its
    threads, is returned in every case; when a tool call raised, it comes
    inside ``ToolError``.

    Codex gives up on a model request after some attempts, and on a rate limit
    at once. It is then asked to go on with the same conversation, without a
    new text, ``settings.retries`` times and ``settings.retry_wait_s`` apart.

    ``said(kind, text)`` receives what Codex writes besides its tool calls: each
    ``message``, and the summary of its ``reasoning`` when Codex gives one.

    The existing folder ``record`` receives the rollout however the turn ends:
    ``codex_messages.jsonl`` (see ``AppServer``), Codex's own ``rollout-*.jsonl``
    files, ``codex_setup.json`` with the command and model entry Codex ran
    with, and ``codex_stderr.log``. Call it on the main thread, which is where
    Python handles the signal of a forced stop.
    """
    switches = codex_switches(settings)
    started = time.monotonic()
    tool_time = 0.0
    usage: dict[str, dict] = {}  # running total per Codex thread
    usage_updates = tool_calls = retries = 0
    stop_reason, error, codex, actual_model = "model_stopped", None, None, None
    # Why the model is not answering, or None while it does. Time that runs out
    # meanwhile says nothing about the agent.
    trouble: str | None = "The model has not answered yet"
    tool_failure: Exception | None = None

    def deadline() -> float:
        return started + tool_time + settings.time_limit_s

    with _terminated_as_exit(), tempfile.TemporaryDirectory(prefix="codex-harness-") as root:
        work = os.path.join(root, "work")
        os.mkdir(work)
        server: AppServer | None = None
        try:
            command, env, entry = _private_codex(Path(root), settings, switches)
            setup = {"command": command, "catalog_entry": entry}
            (record / "codex_setup.json").write_text(
                json.dumps(setup, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            server = AppServer(command, env, work, record)
            codex = server.request(
                "initialize",
                {
                    "clientInfo": {"name": "xpolicylab_codex", "version": "1"},
                    "capabilities": {"experimentalApi": True},
                },
                deadline(),
            ).get("userAgent")
            server.send({"method": "initialized", "params": {}})
            thread = server.request(
                "thread/start",
                {
                    "model": settings.model,
                    "cwd": work,
                    # Codex writes its rollout of the thread into its private home.
                    "ephemeral": False,
                    "approvalPolicy": "never",
                    "sandbox": "read-only",
                    "config": {"model_reasoning_effort": settings.effort},
                    # Replaces Codex's instructions for coding work.
                    "baseInstructions": instructions,
                    "dynamicTools": tools.specs,
                },
                deadline(),
            )
            actual_model = thread.get("model")
            thread_id = thread["thread"]["id"]

            def start_turn(*texts: str) -> str:
                content = [{"type": "text", "text": text} for text in texts]
                turn = {"threadId": thread_id, "input": content}
                return server.request("turn/start", turn, deadline())["turn"]["id"]

            turn_id = start_turn(task)
            interrupted = False

            def interrupt() -> None:
                """Tell Codex to stop the turn. Its answer is not waited for."""
                nonlocal interrupted
                if not interrupted:
                    interrupted = True
                    params = {"threadId": thread_id, "turnId": turn_id}
                    server.send({"id": 0, "method": "turn/interrupt", "params": params})

            # Once the episode is over, Codex is given a short time to report
            # the usage of its last request before the turn is interrupted.
            wind_down: float | None = None
            while True:
                limit = deadline() if wind_down is None else min(deadline(), wind_down)
                try:
                    message = server.receive(limit)
                except TimeoutError:
                    if wind_down is None or interrupted:
                        raise
                    interrupt()
                    wind_down = time.monotonic() + settings.end_wait_s
                    continue
                method, params = message.get("method"), message.get("params") or {}
                if method in ("thread/tokenUsage/updated", "item/tool/call"):
                    trouble = None
                if method == "thread/tokenUsage/updated":
                    # Codex sends each thread's running total after a model
                    # request. Threads of sub-agents report their own.
                    total = params["tokenUsage"]["total"]
                    if usage.get(params["threadId"]) != total:
                        usage[params["threadId"]] = total
                        usage_updates += 1
                    if tools.ended:  # the last request has been counted
                        interrupt()
                elif method == "item/tool/call":
                    tool_calls += 1
                    late = tools.ended
                    if late:
                        data: dict[str, Any] | str = {
                            "error": {"code": "EPISODE_ENDED", "message": "The episode has ended."}
                        }
                        images: dict[str, bytes] = {}
                    else:
                        call_started = time.monotonic()
                        try:
                            data, images = tools.call(params.get("tool"), params.get("arguments"))
                        except Exception as failure:  # the simulator failed; Codex is stopped
                            tool_failure = failure
                            break
                        finally:
                            tool_time += time.monotonic() - call_started
                    server.send({"id": message["id"], "result": _content_items(data, images)})
                    if late:  # replied first, so the usage of that request can still arrive
                        interrupt()
                    elif tools.ended and wind_down is None:
                        wind_down = time.monotonic() + settings.end_wait_s
                elif method == "item/completed":
                    item = params["item"]
                    kind, text = {
                        "agentMessage": ("message", item.get("text")),
                        "reasoning": ("reasoning", "\n".join(item.get("summary") or [])),
                    }.get(item["type"], (None, None))
                    if text:
                        said(kind, text)
                elif method == "error":  # Codex tries the request again, or its turn fails next
                    trouble = str(params.get("error"))
                elif method == "turn/completed" and params["turn"]["id"] == turn_id:
                    if params["turn"].get("status") != "failed" or tools.ended:
                        break
                    reason = params["turn"].get("error") or {}
                    trouble = str(reason)
                    if reason.get("codexErrorInfo") == "contextWindowExceeded":
                        stop_reason = "context_full"
                        break
                    if retries == settings.retries:
                        stop_reason, error = "codex_error", trouble
                        break
                    retries += 1
                    time.sleep(settings.retry_wait_s)
                    turn_id = start_turn()
                elif method and message.get("id") is not None:
                    refusal = {"code": -32601, "message": f"{method} is not served here"}
                    server.send({"id": message["id"], "error": refusal})
        except TimeoutError:
            if not tools.ended:
                stop_reason, error = ("codex_error", trouble) if trouble else ("time_limit", None)
        except (RuntimeError, OSError) as failure:  # Codex stopped or refused a request
            if not tools.ended:
                stop_reason, error = "codex_error", str(failure)
        finally:
            elapsed = time.monotonic() - started  # the time Codex takes to exit is not its own
            if server is not None:
                server.close(settings.end_wait_s)
            _keep_rollouts(Path(root) / "codex", record)

    if tool_failure is not None:
        stop_reason, error = "tool_error", f"{type(tool_failure).__name__}: {tool_failure}"
    elif tools.ended:
        stop_reason = "episode_ended"
    tokens: dict[str, int] = {}
    for total in usage.values():  # the counts as Codex reports them
        for key, count in total.items():
            if isinstance(count, int) and not isinstance(count, bool):
                tokens[key] = tokens.get(key, 0) + count
    # agent.py adds these keys to report.json.
    report = {
        # How Codex names itself, with its version. Null when it did not start.
        "codex": codex,
        # The model that Codex says it ran, or the requested one when it named none.
        "model": actual_model or settings.model,
        # The requested reasoning effort.
        "reasoning_effort": settings.effort,
        # Why the turn ended:
        #   episode_ended  Codex called finish, or the environment ended the episode, normally
        #                  because the step budget was used up
        #   model_stopped  Codex ended its turn without calling finish
        #   time_limit     Codex used up time_limit_s
        #   context_full   the conversation outgrew the model's context window
        #   codex_error    Codex failed, or the model stopped answering; do not score the episode
        #   tool_error     the environment failed in a tool call; do not score the episode
        "stop_reason": stop_reason,
        # Token usage of the episode under Codex's own names, such as totalTokens. inputTokens
        # includes cachedInputTokens, and outputTokens includes reasoningOutputTokens.
        "tokens": tokens,
        # Model requests that reported their usage.
        "usage_updates": usage_updates,
        # Times that Codex was asked to go on after a failed model request.
        "retries": retries,
        # Tool calls that Codex made, those returned with an error included.
        "tool_calls": tool_calls,
        # Seconds that count toward time_limit_s: the turn without the time inside tool calls.
        "agent_time_s": round(elapsed - tool_time, 1),
        # Seconds inside tool calls, most of it simulation.
        "tool_time_s": round(tool_time, 1),
    }
    if error is not None:
        # Why Codex or a tool call failed. Missing when nothing failed.
        report["error"] = error
    if tool_failure is not None:
        raise ToolError(report) from tool_failure
    return report
