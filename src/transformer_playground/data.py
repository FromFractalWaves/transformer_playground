"""Memory-mapped character streams and independent window selection."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .tokenizer import CharacterTokenizer


@dataclass(frozen=True)
class Seeds:
    initialization: int
    training: int
    validation: int = 1001
    sweep: int = 1002

    @classmethod
    def for_replicate(cls, replicate: int):
        init, train = np.random.SeedSequence(replicate).generate_state(2)
        return cls(int(init), int(train))


def load_cache(directory: Path):
    manifest = json.loads((directory / "manifest.json").read_text())
    tokenizer = CharacterTokenizer(manifest["characters"])
    if (manifest["vocab_size"], manifest["eos"], manifest["unknown"], manifest["dtype"]) != (
        len(tokenizer), tokenizer.eos, tokenizer.unknown, "<u2"
    ):
        raise ValueError("Incompatible tokenizer metadata")
    streams = {}
    for name in ("train", "validation"):
        stats = manifest["splits"][name]
        tokens = np.memmap(directory / f"{name}.bin", dtype="<u2", mode="r")
        if len(tokens) != stats["tokens"] or hashlib.sha256(tokens).hexdigest() != stats["sha256"]:
            raise ValueError(f"Invalid {name} cache")
        streams[name] = tokens
    return tokenizer, streams


class Windows:
    """Sample uniformly with replacement. Save rng.bit_generator.state to resume."""

    def __init__(self, tokens: np.ndarray, seed: int, context: int = 256):
        if context < 1 or len(tokens) <= context:
            raise ValueError("Need a positive context and at least one extra target token")
        self.tokens = tokens
        self.context = context
        self.rng = np.random.default_rng(seed)

    def sample_starts(self, count: int) -> np.ndarray:
        return self.rng.integers(0, len(self.tokens) - self.context, size=count)

    def batch(self, starts: np.ndarray):
        if np.any(starts < 0) or np.any(starts >= len(self.tokens) - self.context):
            raise IndexError("Window outside token stream")
        # Gather T+1 tokens per row so the last input also has a target.
        indices = starts[:, None] + np.arange(self.context + 1)
        rows = torch.from_numpy(self.tokens[indices].astype(np.int64))
        return rows[:, :-1], rows[:, 1:]
