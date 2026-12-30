"""Run a B2 baseline segment from the repository root."""

import argparse
import json
import os
from pathlib import Path

import torch

from transformer_playground.data import load_cache
from transformer_playground.training import Config, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--horizon", type=int, required=True)
    parser.add_argument("--stop", type=int, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--interval", type=int, default=100)
    parser.add_argument("--microbatch", type=int, default=8)
    parser.add_argument("--replicate", type=int, default=11)
    parser.add_argument("--clip", type=lambda value: None if value == "none" else float(value),
                        default=1.0, help="Positive global gradient norm threshold or none")
    parser.add_argument("--deterministic", action="store_true",
                        help="Require deterministic PyTorch kernels for replay checks")
    args = parser.parse_args()
    if args.deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
    data = Path("data/tinystories")
    manifest = json.loads(Path(__file__).with_name("manifest.json").read_text())
    if json.loads((data / "manifest.json").read_text()) != manifest:
        raise ValueError("Local dataset differs from the experiment manifest")
    _, streams = load_cache(data)
    config = Config(horizon=args.horizon, clip=args.clip, interval=args.interval,
                    microbatch=args.microbatch, replicate=args.replicate)
    train(config, streams, manifest, args.output, args.stop, args.resume)


if __name__ == "__main__":
    main()
