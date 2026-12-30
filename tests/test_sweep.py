import json
from dataclasses import asdict, replace
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

from transformer_playground import sweep
from transformer_playground.training import Config

experiment = run_path(str(Path(__file__).parents[1] / "experiments/001_depth_width/sweep.py"))


def test_sweep_matrix():
    build = experiment["build_jobs"]
    stage1 = build("stage1", horizon=10000)
    stage2 = build("stage2", horizon=10000)
    assert list(stage1) == list(build("stage1", horizon=10000))
    assert len(stage1) == 27 and len(stage2) == 6
    assert set(build("pilot", horizon=10000)) == {"A1-seed11", "B2-seed11", "C3-seed11"}
    for jobs, size in [(stage1, 9), (stage2, 2)]:
        assert [c.replicate for c in jobs.values()] == [s for s in (11, 22, 33) for _ in range(size)]
        assert len({(c.replicate, c.n_layers, c.d_model) for c in jobs.values()}) == len(jobs)
    counts = {name: experiment["parameter_count"](c, 176)
              for name, c in (stage1 | stage2).items() if c.replicate == 11}
    assert counts["B2-seed11"] == 810112
    assert counts["D1-seed11"] == 832256
    assert counts["D2-seed11"] == 799808


def test_interrupted_sweep(tmp_path, monkeypatch):
    config = Config(horizon=100, device="cpu", n_layers=1, d_model=32, context=8,
                    batch=2, microbatch=2, validation_windows=2, interval=5)
    jobs = {"one": config, "two": replace(config, replicate=22)}
    streams = dict(train=np.arange(300) % 17, validation=np.arange(100) % 17)
    root = tmp_path / "pilot"
    args = (root, jobs, streams, {"vocab_size": 17}, 6)
    real_train = sweep.train

    def interrupt(c, streams, manifest, output, stop, resume):
        real_train(c, streams, manifest, output, 5, resume)
        with (output / "metrics.jsonl").open("a") as log:
            log.write('{"step":6,"partial":true}\n')
        raise KeyboardInterrupt()

    monkeypatch.setattr(sweep, "train", interrupt)
    with pytest.raises(KeyboardInterrupt):
        sweep.execute(*args)
    first = root / "one"
    assert "KeyboardInterrupt" in (first / "failures.jsonl").read_text()
    assert not (root / "two").exists()
    monkeypatch.setattr(sweep, "train", real_train)
    sweep.execute(*args)
    assert (first / "attempt-0001/latest.pt").exists()
    assert "partial" in (first / "attempt-0000/metrics.jsonl").read_text()
    for name in jobs:
        rows = [json.loads(line) for line in (root / name / "metrics.jsonl").read_text().splitlines()]
        assert [r["step"] for r in rows] == list(range(7))
        assert "partial" not in rows[-1]
        assert json.loads((root / name / "status.json").read_text())["state"] == "complete"
    monkeypatch.setattr(sweep, "train", lambda *args: pytest.fail("Retrained finished job"))
    sweep.execute(*args)
    with pytest.raises(ValueError, match="settings changed"):
        sweep.execute(*args[:-1], 7)

def test_stage2_requires_matching_b2(tmp_path):
    build = experiment["build_jobs"]
    stage1 = build("stage1", horizon=10000)
    stage2 = build("stage2", horizon=10000)
    plan = dict(dataset={}, stop=10000, deterministic=True,
                jobs=[(name, asdict(c)) for name, c in stage1.items()])
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    for seed in (11, 22, 33):
        directory = tmp_path / f"B2-seed{seed}"
        directory.mkdir()
        (directory / "status.json").write_text('{"state":"complete"}')
    check = experiment["check_stage1"]
    check(tmp_path, stage2, {}, 10000)
    different = build("stage2", horizon=10000, validation_windows=512)
    with pytest.raises(ValueError, match="compatible"):
        check(tmp_path, different, {}, 10000)
