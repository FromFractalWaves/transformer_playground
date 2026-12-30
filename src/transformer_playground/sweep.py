"""Run a fixed sequence of training jobs, preserving every attempt."""

import fcntl
import json
from dataclasses import asdict
from pathlib import Path

import torch

from .data import Seeds, Windows
from .training import train


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def completed_segments(directory, config, manifest, stop, validation_starts):
    """Read only the committed prefix of each attempt, ignoring trailing updates."""
    last = -1
    checkpoint = None
    rows = []
    for attempt in sorted(directory.glob("attempt-*")):
        path = attempt / "latest.pt"
        if not path.exists():
            continue
        metadata = json.loads((attempt / "run.json").read_text())
        if metadata["validation_starts"] != validation_starts:
            raise ValueError(f"Validation windows changed in {attempt}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        expected = dict(config=asdict(config), seeds=asdict(Seeds.for_replicate(config.replicate)),
                        dataset=manifest)
        end = state["step"]
        if state["identity"] != expected or not last < end <= stop:
            raise ValueError(f"Unexpected checkpoint at {path}")
        with (attempt / "metrics.jsonl").open() as source:
            for step in range(last + 1, end + 1):
                row = json.loads(source.readline())
                if row["step"] != step:
                    raise ValueError(f"Missing metric at step {step} in {attempt}")
                rows.append(row)
        if "validation_loss" not in rows[-1]:
            raise ValueError(f"Missing validation at {path}")
        checkpoint, last = path, end
    return checkpoint, rows


def execute(root: Path, jobs, streams, manifest, stop, *, expected_starts=None):
    """Run serially under an exclusive lock. Retry failures on the next invocation."""
    configs = list(jobs.values())
    if not configs or not 1 <= stop <= min(c.horizon for c in configs):
        raise ValueError("Expected jobs and a stop within every schedule")
    first = configs[0]
    if any((c.context, c.validation_windows) != (first.context, first.validation_windows)
           for c in configs):
        raise ValueError("All jobs must share validation settings")
    windows = Windows(streams["validation"], Seeds.for_replicate(first.replicate).validation,
                      first.context)
    plan = dict(jobs=[(name, asdict(c)) for name, c in jobs.items()], stop=stop,
                dataset=manifest, deterministic=torch.are_deterministic_algorithms_enabled(),
                validation_starts=windows.sample_starts(first.validation_windows).tolist())
    if expected_starts is not None and plan["validation_starts"] != expected_starts:
        raise ValueError("Computed validation windows differ from the frozen selection")
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = root / "plan.json"
        if path.exists():
            if json.loads(path.read_text()) != json.loads(json.dumps(plan)):
                raise ValueError(f"Sweep settings changed. Use a new directory instead of {root}")
        else:
            write_json(path, plan)
        for name, config in jobs.items():
            directory = root / name
            directory.mkdir(exist_ok=True)
            status = directory / "status.json"
            try:
                resume, rows = completed_segments(directory, config, manifest, stop, plan["validation_starts"])
                if len(rows) != stop + 1:
                    number = len(list(directory.glob("attempt-*")))
                    attempt = directory / f"attempt-{number:04d}"
                    write_json(status, dict(state="running", attempt=attempt.name))
                    print(f"Training {name} from step {len(rows)}", flush=True)
                    train(config, streams, manifest, attempt, stop, resume)
                    resume, rows = completed_segments(directory, config, manifest, stop, plan["validation_starts"])
                else:
                    print(f"Skipping completed {name}", flush=True)
                if len(rows) != stop + 1:
                    raise ValueError(f"Incomplete run {name}")
                temporary = directory / "metrics.tmp"
                with temporary.open("w") as target:
                    for row in rows:
                        print(json.dumps(row, allow_nan=False), file=target)
                temporary.replace(directory / "metrics.jsonl")
                write_json(status, dict(state="complete", step=stop,
                                        checkpoint=str(resume.relative_to(directory)),
                                        validation_loss=rows[-1]["validation_loss"]))
            except (Exception, KeyboardInterrupt) as error:
                failure = dict(state="failed", error=repr(error))
                write_json(status, failure)
                with (directory / "failures.jsonl").open("a") as log:
                    print(json.dumps(failure), file=log)
                raise
