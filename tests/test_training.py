import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from transformer_playground.training import Config, learning_rate, train


def test_schedule():
    config = Config(horizon=1000)
    assert learning_rate(config, 1) == pytest.approx(config.peak_lr / 50)
    assert learning_rate(config, 50) == config.peak_lr
    assert learning_rate(config, 100) > 0.99 * config.peak_lr
    assert learning_rate(config, 1000) == 0


def rows(path):
    return [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]


@pytest.fixture
def single_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_resume(tmp_path, single_thread, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    config = Config(horizon=100, device=device, n_layers=1, d_model=32,
                    context=8, batch=4, microbatch=2, validation_windows=5, interval=3)
    streams = dict(train=np.arange(500) % 17, validation=np.arange(100) % 17)
    manifest = dict(vocab_size=17)
    full, part, rest = [tmp_path / name for name in ("full", "part", "rest")]
    train(config, streams, manifest, full, 7)
    train(config, streams, manifest, part, 4)
    train(config, streams, manifest, rest, 7, part / "latest.pt")
    reference = rows(full)
    resumed = rows(part) + rows(rest)
    assert [r["step"] for r in reference if "validation_loss" in r] == [0, 1, 3, 5, 6, 7]
    for step in (0, 1, 5):
        saved = torch.load(full / f"step-{step:05d}.pt", weights_only=True)
        assert saved["step"] == step
    assert [r["step"] for r in resumed] == list(range(8))
    for a, b in zip(reference, resumed, strict=True):
        for key in ("train_loss", "validation_loss", "lr", "grad_norm"):
            if key in a:
                assert a[key] == b[key]
        assert b["elapsed_seconds"] >= b["train_seconds"]
        assert b["tokens"] == 32 * b["step"]
        assert b["estimated_flops"] == b["tokens"] * (6 * (12 * 32**2 + 17 * 32) + 12 * 8 * 32)
    assert resumed[5]["elapsed_seconds"] > resumed[4]["elapsed_seconds"]
    a, b = [torch.load(path / "latest.pt", weights_only=True) for path in (full, rest)]
    assert a["sampler"] == b["sampler"]
    for key in a["model"]:
        assert torch.equal(a["model"][key], b["model"][key])
    for index, state in a["optimizer"]["state"].items():
        for key, value in state.items():
            assert torch.equal(value, b["optimizer"]["state"][index][key])
    with pytest.raises(ValueError, match="mismatch"):
        train(replace(config, horizon=200), streams, manifest, tmp_path / "bad", 7, part / "latest.pt")
    with pytest.raises(FileExistsError):
        train(config, streams, manifest, full, 7)


def test_accumulation_matches_full_batch(single_thread):
    from copy import deepcopy

    from transformer_playground.data import Windows
    from transformer_playground.model import Decoder
    from transformer_playground.training import update

    config = Config(horizon=100, device="cpu", context=8, batch=4, microbatch=2)
    windows = Windows(np.arange(500) % 17, seed=42, context=8)
    starts = windows.sample_starts(4)
    torch.manual_seed(17)
    a = Decoder(17, n_layers=1, d_model=32)
    b = deepcopy(a)
    for model, c in [(a, config), (b, replace(config, microbatch=4))]:
        optimizer = torch.optim.AdamW(model.parameters())
        update(model, optimizer, windows, starts, c, c.peak_lr)
    for p, q in zip(a.parameters(), b.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("threshold", [0, -1, float("nan"), float("inf")])
def test_invalid_clipping(threshold):
    with pytest.raises(ValueError, match="Clipping"):
        Config(horizon=100, clip=threshold)


def test_clipping_preserves_reported_norm(single_thread):
    from copy import deepcopy

    from transformer_playground.data import Windows
    from transformer_playground.model import Decoder
    from transformer_playground.training import update

    config = Config(horizon=100, device="cpu", context=8, batch=4, microbatch=2)
    windows = Windows(np.arange(500) % 17, seed=42, context=8)
    starts = windows.sample_starts(4)
    model = Decoder(17, n_layers=1, d_model=32)
    clipped = deepcopy(model)
    results = []
    for net, threshold in [(model, None), (clipped, 0.01)]:
        optimizer = torch.optim.AdamW(net.parameters())
        results.append(update(net, optimizer, windows, starts,
                              replace(config, clip=threshold), config.peak_lr))
    assert results[0] == results[1]
    assert results[0][1] > 0.01
    for net, expected in [(model, results[0][1]), (clipped, 0.01)]:
        norm = torch.linalg.vector_norm(torch.cat([p.grad.flatten() for p in net.parameters()]))
        assert norm.item() == pytest.approx(expected, rel=1e-5)
