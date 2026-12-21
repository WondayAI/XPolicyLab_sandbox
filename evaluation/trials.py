"""Native trial budgets, layout scheduling and atomic per-run results."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import fcntl
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile


def package_version(distribution, root):
    """Use the actual checkout for source runs, including an uninstalled SDK."""
    if (root / ".git").exists():
        try:
            return subprocess.check_output(
                ["git", "-C", str(root), "describe", "--always", "--abbrev=40", "--dirty"],
                text=True, stderr=subprocess.DEVNULL, timeout=3,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def _write_atomic(path, content):
    tmp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    staging = Path(tmp.name)
    try:
        with tmp:
            tmp.write(content)
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


@contextmanager
def lock_output_dir(directory: Path | None):
    """Hold an exclusive non-blocking lock on the output directory without creating files."""
    if directory is None:
        yield
        return
    directory.mkdir(parents=True, exist_ok=True)
    fd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise FileExistsError(f"Evaluation output directory is already in use: {directory}") from exc
        if (directory / "_result.json").exists():
            raise FileExistsError(f"Evaluation results already exist in {directory}")
        yield
    finally:
        os.close(fd)


def publish_report(directory, report):
    """Publish the JSON completion marker last, after all cleanup succeeds."""
    dest = directory / "_result.json"
    if dest.exists():
        raise FileExistsError(f"Evaluation results already exist in {directory}")
    content = json.dumps(report, allow_nan=False, indent=2) + "\n"
    text = directory / "_result.txt"
    if "eval_instruction" in report:
        _write_atomic(text, f"Instruction Type: {report['eval_instruction']}\n\n{report['success_rate']}\n")
    try:
        _write_atomic(dest, content)
    except BaseException:
        if "eval_instruction" in report:
            text.unlink(missing_ok=True)
        raise


def configure_dojo(provider, args):
    """Apply task and inventory limits independently of the simulator's batch width."""
    requested = args.num_envs or 1
    native, available = provider.evaluation_limits(args.task, args.robot, args.seed)
    if native < 1 or available < 1:
        raise ValueError(f"No RoboDojo evaluation layouts for {args.task} (seed={args.seed})")
    # Preserve the positional launcher's rounds override, using the requested
    # parallelism before cluttered scenes reduce the actual batch width.
    requested_total = args.eval_num or (args.episodes * requested if args.episodes else native)
    args.target = min(requested_total, native)
    args.available = available
    limit = provider.num_envs_limit(args.task, args.robot)
    if args.task.endswith("_random") and requested > limit:
        print(f"[ENV] {args.task} num_envs capped {requested} -> {limit}", flush=True)
        args.num_envs = limit
    print(f"[ENV] {args.task} target={args.target}, available layouts={available}", flush=True)


@dataclass
class Trials:
    target: int
    available: int | None = None
    details: list = field(default_factory=list)
    skipped: list = field(default_factory=list)
    rounds: int = 0
    next_layout: int = 0
    retry: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    inactive_slots: list = field(default_factory=list)

    @property
    def remaining(self):
        return self.target - len(self.details)

    def layouts(self, count):
        """A PhysX replay retains the original slot IDs, including any holes."""
        if self.retry:
            batch, self.retry = self.retry, []
            return batch
        size = min(count, self.remaining)
        end = self.next_layout + size
        if self.available is not None:
            end = min(end, self.available)
        batch = list(range(self.next_layout, end))
        self.next_layout = end
        return batch

    def broken(self, layouts, bad_ids, unstable=()):
        live = {i for i, layout in enumerate(layouts) if layout is not None}
        bad = live.intersection(bad_ids)
        if not bad:
            raise RuntimeError("PhysX failure did not identify any live slot")
        self.retry = list(layouts)
        for i in sorted(bad | live.intersection(unstable)):
            self.skipped.append(layouts[i])
            self.retry[i] = None
            if i in bad and (self.available is None or self.next_layout < self.available):
                self.retry[i] = self.next_layout
                self.next_layout += 1
        if all(layout is None for layout in self.retry):
            self.retry = []

    def record(self, result, ids, scores, *, dojo, limits=None, inactive=()):
        excluded = set(result.get("summary", {}).get("invalid_env_ids", []))
        successes = result["goal_success"]
        values = iter(scores)
        for i, index in enumerate(ids):
            if dojo and index is None:
                continue
            if i in inactive:
                self.inactive_slots.append({"round": self.rounds + 1, "slot": i})
                continue
            if i in excluded:
                self.skipped.append(index)
                continue
            detail = {
                "layout_id" if dojo else "seed": index,
                "round": self.rounds + 1, "slot": i,
                "score": next(values),
                "success": successes[i],
            }
            if limits is not None:
                detail.update(max_steps=limits[i], step_count=result["step_counts"][i])
            self.details.append(detail)
        self.rounds += 1

    def report(self):
        n = len(self.details)
        mean = sum(d["score"] for d in self.details) / n if n else None
        rate = sum(d["success"] for d in self.details) / n if n else None
        return {
            **self.metadata,
            "target": self.target, "eval_time": n, "rounds": self.rounds,
            "target_reached": n == self.target,
            "success_rate": rate, "mean_score": mean,
            "score": 100 * mean if n else None,
            "details": dict(enumerate(self.details)),
            "skipped_layout_ids": self.skipped,
            "inactive_slots": self.inactive_slots,
        }

    def save(self, directory):
        if directory is None:
            return
        data = self.report()
        data.update(next_layout=self.next_layout, retry=self.retry, available=self.available)
        _write_atomic(directory / "progress.json", json.dumps(data, allow_nan=False, indent=2) + "\n")

    @classmethod
    def resume(cls, target, available, directory: Path | None):
        if directory is None or not (directory / "progress.json").is_file():
            return cls(target, available)
        data = json.loads((directory / "progress.json").read_text(encoding="utf-8"))
        if (target, available) != (data["target"], data["available"]):
            raise RuntimeError("RoboDojo evaluation budget or layout inventory changed during restart")
        return cls(target, available, details=list(data["details"].values()), skipped=data["skipped_layout_ids"],
                   rounds=data["rounds"], next_layout=data["next_layout"], retry=data["retry"],
                   inactive_slots=data.get("inactive_slots", []))
