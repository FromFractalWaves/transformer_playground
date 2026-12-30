import csv
from pathlib import Path

import pytest
import torch

from transformer_playground.training import Config, learning_rate


def test_pilot_schedule_matches_production_prefix():
    c = Config(horizon=10000)
    # Independent PyTorch schedule reference, including the warmup boundary.
    parameter = torch.nn.Parameter(torch.ones(()))
    optimizer = torch.optim.SGD([parameter], lr=c.peak_lr)
    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1/500, total_iters=499)
    for step in range(1, 501):
        assert learning_rate(c, step) == pytest.approx(optimizer.param_groups[0]["lr"])
        optimizer.step()
        warmup.step()


def test_archived_pilot():
    path = Path(__file__).parents[1] / "experiments/001_depth_width/pilot.csv"
    with path.open() as source:
        records = list(csv.DictReader(source))
    expected = sorted(set(range(0, 1001, 100)) | {1, 5, 10, 25, 50, 250})
    for model in ("A1", "B2", "C3"):
        rows = [r for r in records if r["model"] == model]
        assert [int(r["step"]) for r in rows] == expected
        for row in rows:
            assert int(row["tokens"]) == 8192 * int(row["step"])
            assert float(row["elapsed_seconds"]) >= float(row["train_seconds"])
            assert 0 <= int(row["clipped"]) <= int(row["step"])
