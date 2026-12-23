"""Codex as an XPolicyLab policy: one Codex turn per episode."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from collections.abc import Mapping
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from XPolicyLab.policy_template import BasePolicy

from .app_server import ToolError, codex_switches, run_turn
from .record import Recorded, Transcript
from .settings import DEPLOYMENT_KEYS, Settings
from .tools import INSTRUCTIONS, NARRATE, SandboxTools


class Agent(BasePolicy):
    """Give the tools of each episode to a fresh Codex and keep its record."""

    max_num_envs = 1
    deployment_keys = frozenset(DEPLOYMENT_KEYS)

    def __init__(self, policy_cfg: Mapping[str, Any]) -> None:
        settings = Settings.from_deployment(policy_cfg)
        codex_switches(settings)  # a bad settings file, login or key fails before any step
        codex = shutil.which(settings.codex_bin)
        if codex is None:
            raise ValueError(f"No Codex executable {settings.codex_bin!r}; see codex_bin in deploy.yml")
        # Codex starts in a directory of its own, where a relative path would not lead to it.
        self.settings = replace(settings, codex_bin=os.path.abspath(codex))
        self.episodes = 0

    def reset(self) -> None:
        """Nothing to clear: each episode has its own tools and its own Codex."""

    def close(self) -> None:
        """Nothing to release: Codex exits at the end of each episode."""

    def run_turn(self, tools: SandboxTools) -> dict[str, Any]:
        """Let Codex work on the episode of ``tools`` and return the report.

        A new folder in ``record_dir`` receives the record, with the report as
        ``report.json``. When Codex fails, or the environment fails in a tool
        call, the report is written first and the failure is then raised,
        because the steps so far do not show what the policy can do.
        """
        started, settings = time.monotonic(), self.settings
        self.episodes += 1
        env = tools.env
        settings.record_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        folder = Path(tempfile.mkdtemp(prefix=f"{Path(env.task_name).name}-{stamp}-", dir=settings.record_dir))
        print(f"[codex] record in {folder}", flush=True)
        transcript = Transcript(folder, tools.task)
        failure: BaseException | None = None
        try:
            turn = run_turn(
                Recorded(tools, folder, transcript), tools.task, settings,
                instructions=INSTRUCTIONS + (NARRATE if settings.narrate else ""),
                record=folder, said=transcript.said,
            )
            if turn["stop_reason"] == "codex_error":
                failure = RuntimeError(f"Codex failed: {turn['error']}")
        except ToolError as error:
            turn, failure = error.report, error.__cause__
        report = {
            # Which episode this is. The examiner's result lists the trials in the order of
            # `round`, which counts the episodes of this process from 1.
            "round": self.episodes,
            # task_name, bench_name and, when the examiner shares it, the reset seed.
            **env.case_metadata(),
            "env_cfg_type": env.env_cfg_type,
            # The task text exactly as Codex received it at the start of the turn.
            "instruction": tools.task,

            # The settings of deploy.yml as used. Holds no key, only the variable's name.
            "settings": {key: str(value) if isinstance(value, Path) else value
                         for key, value in asdict(settings).items()},

            # What ran, did and used what: the keys explained at the end of run_turn in app_server.py.
            **turn,

            # How Codex left the episode. The score is the examiner's and is not here.
            # Codex's own verdict, {"status": "done" or "give_up", "summary": text}, or null when
            # it never called finish. A claim of the model, not a result.
            "finish": tools.finish,
            # Control steps {"used", "limit", "remaining"}. deploy.py holds still for the rest.
            "steps": tools.steps(),
            # Wall time in seconds, Codex and tools together.
            "elapsed_s": round(time.monotonic() - started, 1),
        }
        (folder / "report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        transcript.ended(report)
        steps = report["steps"]
        print(
            f"[codex] stop={report['stop_reason']} steps={steps['used']}/{steps['limit']} "
            f"tokens={report['tokens'].get('totalTokens', 0)} tool_calls={report['tool_calls']} "
            f"agent_s={report['agent_time_s']}",
            flush=True,
        )
        if failure is not None:
            raise failure
        return report
