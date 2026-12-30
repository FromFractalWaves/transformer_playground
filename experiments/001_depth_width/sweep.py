"""Preview the experiment order. Training requires an explicit --execute."""

import argparse
import json
import os
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from transformer_playground.data import Seeds, load_cache
from transformer_playground.model import Decoder
from transformer_playground.sweep import execute
from transformer_playground.training import Config

GRID = {f"{letter}{column}": (depth, width)
        for letter, depth in zip("ABC", (2, 4, 8))
        for column, width in enumerate((64, 128, 256), 1)}
MATCHED = {"D1": (1, 256), "D2": (16, 64)}
SHAPES = GRID | MATCHED


def build_jobs(stage, **settings):
    groups = {"pilot": ("A1", "B2", "C3"), "stage1": tuple(GRID), "stage2": tuple(MATCHED)}
    rng = np.random.default_rng(Seeds.for_replicate(11).sweep)
    jobs = {}
    for replicate in ((11,) if stage == "pilot" else (11, 22, 33)):
        for name in rng.permutation(groups[stage]):
            depth, width = SHAPES[name]
            jobs[f"{name}-seed{replicate}"] = Config(
                replicate=replicate, n_layers=depth, d_model=width, **settings)
    return jobs


def parameter_count(config, vocab):
    layers, width = config.n_layers, config.d_model
    with torch.device("meta"):
        model = Decoder(vocab, n_layers=layers, d_model=width, context=config.context)
    count = sum(p.numel() for p in model.parameters())
    if count != vocab * width + 12 * layers * width**2 + (2 * layers + 1) * width:
        raise ValueError("Unexpected parameter count")
    return count


def check_stage1(directory, jobs, manifest, stop):
    """Only reuse B2 when all three production replicates match this protocol."""
    plan = json.loads((directory / "plan.json").read_text())
    if plan["dataset"] != manifest or plan["stop"] != stop or not plan["deterministic"]:
        raise ValueError("Stage 1 protocol differs from Stage 2")
    configs = dict(plan["jobs"])
    for seed in (11, 22, 33):
        name = f"B2-seed{seed}"
        expected = replace(jobs[f"D1-seed{seed}"], n_layers=4, d_model=128)
        status = json.loads((directory / name / "status.json").read_text())
        if configs[name] != json.loads(json.dumps(asdict(expected))) or status["state"] != "complete":
            raise ValueError(f"Missing compatible Stage 1 result for {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "stage1", "stage2"))
    parser.add_argument("--root", type=Path, default=Path("runs/001_depth_width"))
    parser.add_argument("--horizon", type=int, default=10000)
    parser.add_argument("--stop", type=int, help="Default 100 for pilot, full horizon otherwise")
    parser.add_argument("--microbatch", type=int, default=8)
    parser.add_argument("--validation-windows", type=int, default=512)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    stop = args.stop if args.stop is not None else (100 if args.stage == "pilot" else args.horizon)
    if not 1 <= stop <= args.horizon:
        parser.error("Stop must be within the schedule horizon")
    jobs = build_jobs(args.stage, horizon=args.horizon, microbatch=args.microbatch,
                      validation_windows=args.validation_windows)
    manifest = json.loads(Path(__file__).with_name("manifest.json").read_text())
    output = args.root / args.stage
    print(f"{len(jobs)} runs in {output}, stop {stop}, horizon {args.horizon}, "
          f"validation windows {args.validation_windows}, deterministic FP32")
    counts = {}
    for name, config in jobs.items():
        shape = config.n_layers, config.d_model
        if shape not in counts:
            counts[shape] = parameter_count(config, manifest["vocab_size"])
        print(f"{name:12} {shape[0]:2} x {shape[1]:3}  {counts[shape]:9,} parameters")
    if not args.execute:
        return
    if args.stage == "stage2":
        check_stage1(args.root / "stage1", jobs, manifest, stop)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    data = Path("data/tinystories")
    if json.loads((data / "manifest.json").read_text()) != manifest:
        raise ValueError("Local dataset differs from the experiment manifest")
    _, streams = load_cache(data)
    execute(output, jobs, streams, manifest, stop)


if __name__ == "__main__":
    main()
