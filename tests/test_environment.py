"""Offline checks for the installed package and PyTorch runtime."""

import pytest
import torch

import transformer_playground


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_training_runtime(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    # One row per character, with a simple projection to exercise autograd.
    text = "Once upon a time."
    inputs = torch.tensor([[ord(c), 1] for c in text], dtype=torch.float32, device=device)
    weights = torch.ones((2, 1), device=device, requires_grad=True)
    outputs = inputs @ weights
    outputs.sum().backward()

    assert outputs.shape == (len(text), 1)
    torch.testing.assert_close(weights.grad, inputs.sum(dim=0).reshape(2, 1))
