"""Causal character decoder. Inputs are [batch, time], logits [batch, time, vocab]."""

import torch
from torch import nn
from torch.nn import functional as F


HEAD_DIM = 32


def rotate(x, cos, sin):
    """Rotate adjacent channel pairs by the angle for each token position."""
    a, b = x.unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


class CausalAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.heads = width // HEAD_DIM
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, x, cos, sin):
        batch, time, width = x.shape
        # Each projection splits into [batch, heads, time, 32].
        q, k, v = self.qkv(x).view(batch, time, 3, self.heads, HEAD_DIM).permute(2, 0, 3, 1, 4)
        cos, sin = cos.to(q.dtype), sin.to(q.dtype)
        attended = F.scaled_dot_product_attention(
            rotate(q, cos, sin), rotate(k, cos, sin), v, is_causal=True
        )
        return self.out(attended.transpose(1, 2).reshape(batch, time, width))


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.attn_norm = nn.RMSNorm(width, eps=1e-5)
        self.attn = CausalAttention(width)
        self.mlp_norm = nn.RMSNorm(width, eps=1e-5)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width, bias=False),
            nn.GELU(),
            nn.Linear(4 * width, width, bias=False),
        )

    def forward(self, x, cos, sin):
        x = x + self.attn(self.attn_norm(x), cos, sin)
        return x + self.mlp(self.mlp_norm(x))


class Decoder(nn.Module):
    def __init__(self, vocab_size, *, n_layers=4, d_model=128, context=256):
        super().__init__()
        if min(vocab_size, n_layers, d_model, context) < 1 or d_model % HEAD_DIM:
            raise ValueError("Dimensions must be positive and width divisible by 32")
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(Block(d_model) for _ in range(n_layers))
        self.norm = nn.RMSNorm(d_model, eps=1e-5)

        # Relative positions enter Q·K through the difference in rotation angles.
        frequencies = 10000.0 ** (-torch.arange(0, HEAD_DIM, 2).float() / HEAD_DIM)
        angles = torch.arange(context)[:, None] * frequencies
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

        # Same rule at every depth and width. RMSNorm gains start at one.
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, ids):
        if ids.ndim != 2 or not 1 <= ids.size(1) <= self.cos.size(0):
            raise ValueError("Expected [batch, time] with time within context")
        time = ids.size(1)
        x = self.embedding(ids)
        for block in self.blocks:
            x = block(x, self.cos[:time], self.sin[:time])
        # Reuse the embedding matrix as the vocabulary projection.
        return F.linear(self.norm(x), self.embedding.weight)
