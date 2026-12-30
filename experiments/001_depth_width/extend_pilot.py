"""Replay steps 51–100 of the initial pilot, then continue through step 1,000."""

import json
import os
from pathlib import Path

import torch

from sweep import build_jobs
from transformer_playground.data import load_cache
from transformer_playground.training import train


def main():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    data = Path("data/tinystories")
    manifest = json.loads(Path(__file__).with_name("manifest.json").read_text())
    if manifest != json.loads((data / "manifest.json").read_text()):
        raise ValueError("Unexpected dataset")
    _, streams = load_cache(data)
    root = Path("runs/001_depth_width")
    for name, config in build_jobs("pilot", horizon=10000, validation_windows=512).items():
        parent = root / "pilot" / name / "attempt-0000"
        output = root / "pilot-1000" / name
        print(name, flush=True)
        train(config, streams, manifest, output, 1000, parent / "step-00050.pt")
        original = torch.load(parent / "step-00100.pt", map_location="cpu", weights_only=True)
        replay = torch.load(output / "step-00100.pt", map_location="cpu", weights_only=True)
        if original["sampler"] != replay["sampler"] or any(
            not torch.equal(t, replay["model"][key]) for key, t in original["model"].items()
        ):
            raise ValueError(f"Step 100 replay diverged for {name}")
        del original, replay


if __name__ == "__main__":
    main()
