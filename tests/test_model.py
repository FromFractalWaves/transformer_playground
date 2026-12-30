import pytest
import torch
from torch.nn import functional as F

from transformer_playground.model import Decoder, rotate


@pytest.fixture
def model():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(11)
            yield Decoder(176)
    finally:
        torch.set_num_threads(threads)


def test_b2(model):
    assert len(model.blocks) == 4
    assert all(block.attn.heads == 4 for block in model.blocks)
    assert sum(p.numel() for p in model.parameters()) == 810_112
    assert all(not name.endswith("bias") for name, _ in model.named_parameters())
    ids = torch.randint(176, (2, 257))
    logits = model(ids[:, :-1])
    assert logits.shape == (2, 256, 176)
    F.cross_entropy(logits.transpose(1, 2), ids[:, 1:]).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name


def test_causality(model):
    ids = torch.randint(176, (2, 30))
    original = model(ids)
    ids[:, 15:] = (ids[:, 15:] + 1) % 176
    changed = model(ids)
    torch.testing.assert_close(original[:, :15], changed[:, :15])
    assert not torch.allclose(original[:, 15:], changed[:, 15:])


def test_rotary_relative_positions(model):
    x, y = torch.randn(2, 32)
    rx = rotate(x, model.cos, model.sin)
    ry = rotate(y, model.cos, model.sin)
    torch.testing.assert_close(rx[0], x)
    torch.testing.assert_close(rx.norm(dim=-1), x.norm().expand(256))
    # Equal distances give equal dot products regardless of the starting position.
    scores = (rx[:-3] * ry[3:]).sum(-1)
    torch.testing.assert_close(scores, scores[0].expand_as(scores))
    assert not torch.isclose(scores[0], x @ y)


def test_invalid_dimensions(model):
    with pytest.raises(ValueError):
        Decoder(176, d_model=65)
    with pytest.raises(ValueError):
        model(torch.zeros((1, 257), dtype=torch.long))


def test_overfit_tiny_batch(model):
    # The same token requires different predictions in two different contexts.
    ids = torch.randperm(176)[:34].reshape(2, 17)
    ids[1, 7] = ids[0, 7]
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    for _ in range(100):
        optimizer.zero_grad(set_to_none=True)
        logits = model(ids[:, :-1])
        loss = F.cross_entropy(logits.transpose(1, 2), ids[:, 1:])
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        logits = model(ids[:, :-1])
        loss = F.cross_entropy(logits.transpose(1, 2), ids[:, 1:])
    assert loss.item() < 0.1
    assert torch.equal(logits.argmax(-1), ids[:, 1:])
