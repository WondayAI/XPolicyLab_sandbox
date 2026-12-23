"""The settings of ``deploy.yml``, checked. That file explains each one."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Settings:
    model: str
    effort: str
    auth: str
    auth_file: Path
    api_base: str | None
    api_key_env: str
    codex_bin: str
    codex_config: Path
    time_limit_s: float
    end_wait_s: float
    retries: int
    retry_wait_s: float
    max_steps_per_call: int
    max_waypoints: int
    jpeg_quality: int
    decimals: int
    narrate: bool
    record_dir: Path

    @classmethod
    def from_deployment(cls, config: Mapping[str, Any]) -> Settings:
        """Read ``deploy.yml``, where ``ckpt_name`` names the model."""
        missing = [key for key in DEPLOYMENT_KEYS if key not in config]
        if missing:
            raise ValueError(f"deploy.yml has no {', '.join(missing)}")
        values = {item.name: config.get(item.name) for item in fields(cls)}
        values["model"] = config["ckpt_name"]
        login = values["auth_file"] or Path(os.environ.get("CODEX_HOME") or "~/.codex") / "auth.json"
        values["auth_file"] = Path(login).expanduser()
        values["codex_config"] = Path(__file__).parent / Path(values["codex_config"]).expanduser()
        results = Path(os.environ.get("EVAL_RESULT_DIR") or "eval_result")
        records = values["record_dir"] or results / config["policy_name"]
        values["record_dir"] = Path(records).expanduser()
        return cls(**values)

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError("ckpt_name must name the Codex model")
        if self.auth == "api_key":
            if not (str(self.api_base).startswith(("http://", "https://")) and self.api_key_env):
                raise ValueError("auth api_key needs an http(s) api_base and an api_key_env")
        elif self.auth != "subscription":
            raise ValueError("auth must be subscription or api_key")
        if min(self.max_steps_per_call, self.max_waypoints) < 1:
            raise ValueError("max_steps_per_call and max_waypoints must be at least 1")
        if not 1 <= self.jpeg_quality <= 100:
            raise ValueError("jpeg_quality must lie between 1 and 100")
        if min(self.decimals, self.retries, self.retry_wait_s) < 0:
            raise ValueError("decimals, retries and retry_wait_s must not be negative")
        if min(self.time_limit_s, self.end_wait_s) <= 0:
            raise ValueError("time_limit_s and end_wait_s must be positive")


DEPLOYMENT_KEYS = (
    "policy_name", "ckpt_name", *(item.name for item in fields(Settings) if item.name != "model")
)
"""Every key of ``deploy.yml``."""
