import csv
import json
import sys
from pathlib import Path

import pytest
import torch

ANALYSIS = Path(__file__).parents[1] / "experiments/001_depth_width/analysis"
sys.path.insert(0, str(ANALYSIS))
from analyze import DATA, MODELS, SEEDS, TARGETS, crossing, describe
from full_split import blocks, score
sys.path.pop(0)


def test_censoring():
    rows = [dict(step=i, validation_loss=v) for i, v in enumerate([3, 2, 2.5, 1.8])]
    assert crossing(rows, 2) == ("interval", rows[0], rows[1])
    assert crossing(rows, 3) == ("initial", None, rows[0])
    assert crossing(rows, 1) == ("budget", rows[-1], None)
    assert crossing(rows, 1, exhausted=False) == ("failure", rows[-1], None)
    assert describe([1, 2, 3]) == (2, 1)


@pytest.mark.parametrize("length", [2, 256, 257, 258, 513, 532, 1044])
def test_full_split_coverage(length):
    tokens = torch.arange(length)
    batches = list(blocks(tokens, 256, 2))
    assert torch.equal(torch.cat([x.flatten() for x, _ in batches]), tokens[:-1])
    assert torch.equal(torch.cat([y.flatten() for _, y in batches]), tokens[1:])
    assert all(0 < x.size(1) <= 256 and x.size(0) <= 2 for x, _ in batches)


def test_token_weighting():
    # A single final target has a different loss than the preceding full block.
    class Constant(torch.nn.Module):
        def forward(self, x):
            assert not self.training and not torch.is_grad_enabled()
            return torch.tensor([0., 1.]).expand(*x.shape, 2)

    tokens = torch.tensor([0, 0, 0, 0, 0, 1])
    expected = torch.logsumexp(torch.tensor([0., 1.]), 0).item() - .2
    assert score(Constant(), tokens, 4, 2) == pytest.approx(expected)


def read(name):
    with (DATA / name).open() as source:
        return list(csv.DictReader(source))


def test_production_crossings():
    traces = read("validation.csv")
    assert len(traces) == 3531
    targets = read("targets.csv")
    assert len(targets) == 198
    assert read("primary.csv") == targets[:33]
    for row in targets:
        subset = [r for r in traces if r["model"] == row["model"] and r["seed"] == row["seed"]]
        assert len(subset) == 107
        first = next((i for i, r in enumerate(subset) if float(r["validation_loss"]) <= float(row["target"])), None)
        if first is None:
            assert row["status"] == "budget" and row["step_lo"] == "10000" and not row["step_hi"]
        else:
            assert first > 0
            for key in ["step", "tokens", "estimated_flops", "train_seconds"]:
                assert row[key+"_lo"] == subset[first-1][key]
                assert row[key+"_hi"] == subset[first][key]
    for r in read("target_summary.csv"):
        group = [v for v in targets if (v["model"],v["target"]) == (r["model"],r["target"])]
        assert len(group) == 3
        assert sum(bool(v["step_hi"]) for v in group) == int(r["attained"])
        if int(r["attained"]) < 3:
            assert not r["tokens_hi_mean"] and not r["tokens_hi_sd"]


def test_paired_intervals():
    rows = read("paired_targets.csv")
    assert len(rows) == 55 * len(TARGETS) * len(SEEDS) * 4
    bc = [r for r in rows if r["a"]=="B3" and r["b"]=="C3" and
          r["axis"]=="tokens" and r["target"]=="2.0"]
    assert [r["order"] for r in bc] == ["b_earlier","b_earlier","overlap"]
    assert bc[-1]["first_observed_delta"] == "0" and float(bc[-1]["lower"]) < 0 < float(bc[-1]["upper"])


def test_endpoints():
    full = [json.loads(line) for line in (DATA/"full_split.jsonl").read_text().splitlines()]
    assert len(full) == 33 and all(r["targets"] == 19212307 for r in full)
    final = {(r["model"],int(r["seed"])):float(r["scheduled"]) for r in read("final.csv")}
    assert set(final) == {(m,s) for m in MODELS for s in SEEDS}
    for row in read("paired_final.csv"):
        s = int(row["seed"])
        assert float(row["scheduled"]) == final[row["a"],s] - final[row["b"],s]
