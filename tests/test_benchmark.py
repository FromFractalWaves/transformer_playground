"""Check the archived GPU timings and projections without needing a GPU."""

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


def test_benchmark_summary(tmp_path):
    experiment = Path(__file__).parents[1] / "experiments/001_depth_width"
    archive = experiment / "benchmarks"
    for path in archive.glob("*.jsonl"):
        shutil.copy(path, tmp_path)
    subprocess.run([sys.executable, str(experiment / "summarize_benchmark.py"), str(tmp_path)],
                   check=True)
    output = tmp_path / "summary.csv"
    assert output.read_bytes() == (archive / "summary.csv").read_bytes()
    with output.open() as stream:
        summary = {r["model"]: r for r in csv.DictReader(stream)}
    assert len(summary) == 11
    # Independently sum 30 steps per pass and all scheduled overheads per shape.
    for name, row in summary.items():
        projected = []
        for mode in ("deterministic", "deterministic-reverse"):
            with (tmp_path / f"{mode}.jsonl").open() as stream:
                next(stream)
                raw = next(r for r in map(json.loads, stream) if r["shape"] == name)
            training = sum(raw["seconds"]) * 10000 / 30
            evaluation = raw["validation"]["512"]["seconds"]
            checkpoint = sum(raw["checkpoint_seconds"]) / 3
            projected.append(training + 107 * (evaluation + checkpoint))
        assert float(row["scheduled_s"]) == pytest.approx(sum(projected)/2, abs=0.00051)
