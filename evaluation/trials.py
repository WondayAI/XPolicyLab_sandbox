"""Native trial budgets, layout scheduling and atomic per-run results."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path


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

    def record(self, result, ids, scores, *, dojo):
        excluded = set(result.get("summary", {}).get("invalid_env_ids", []))
        successes = result["goal_success"]
        values = iter(scores)
        for i, index in enumerate(ids):
            if index is None:
                continue
            if i in excluded:
                self.skipped.append(index)
                continue
            self.details.append({
                "layout_id" if dojo else "seed": index,
                "score": next(values),
                "success": successes[i],
            })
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
        }

    def save(self, directory, *, final=False):
        if directory is None:
            return
        data = self.report()
        if not final:
            data.update(next_layout=self.next_layout, retry=self.retry, available=self.available)
        name = "_result.json" if final else "progress.json"
        tmp = directory / (name + ".tmp")
        tmp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(directory / name)

    @classmethod
    def resume(cls, target, available, directory: Path | None):
        if directory is None or not (directory / "progress.json").is_file():
            return cls(target, available)
        data = json.loads((directory / "progress.json").read_text(encoding="utf-8"))
        if (target, available) != (data["target"], data["available"]):
            raise RuntimeError("RoboDojo evaluation budget or layout inventory changed during restart")
        return cls(target, available, details=list(data["details"].values()), skipped=data["skipped_layout_ids"],
                   rounds=data["rounds"], next_layout=data["next_layout"], retry=data["retry"])
