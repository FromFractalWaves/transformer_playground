"""Check four matched benchmark passes and estimate the proposed workload."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

from benchmark import MEASURED, SHAPES, SIZES, WARMUP


def read_pass(root, mode, reverse):
    suffix = "-reverse" if reverse else ""
    with (root / f"{mode}{suffix}.jsonl").open() as stream:
        header = json.loads(next(stream))
        records = [json.loads(line) for line in stream]
    if (header["mode"], header["reverse"], header["warmup"], header["measured"],
        header["environment"]["deterministic"]) != (
            mode, reverse, WARMUP, MEASURED, mode == "deterministic"):
        raise ValueError("Unexpected benchmark settings")
    rows = {r["shape"]: r for r in records}
    if len(records) != len(SHAPES) or rows.keys() != SHAPES.keys():
        raise ValueError("Incomplete shape coverage")
    for name, row in rows.items():
        c = row["config"]
        if (c["n_layers"], c["d_model"]) != SHAPES[name] or len(row["seconds"]) != MEASURED:
            raise ValueError(f"Unexpected measurements for {name}")
    return rows


def summarize(name, passes):
    default, det = passes
    config = det[0]["config"]
    if any(row["config"] != config for row in default + det):
        raise ValueError(f"Config mismatch for {name}")
    for key in ("loss", "grad_norm"):
        if det[0][key] != det[1][key]:
            raise ValueError(f"Deterministic {key} changed for {name}")
    if any(det[0]["validation"][str(n)]["loss"] != det[1]["validation"][str(n)]["loss"]
           for n in SIZES):
        raise ValueError(f"Deterministic validation changed for {name}")
    tokens = config["context"] * config["batch"]
    base = [x for r in default for x in r["seconds"]]
    times = [x for r in det for x in r["seconds"]]
    checks = [x for r in det for x in r["checkpoint_seconds"]]
    # Training extrapolation uses the mean so slower steps count toward the total.
    steps = config["horizon"]
    evaluations = len(set(range(0, steps+1, config["interval"])) | set(config["milestones"]) | {steps})
    validation = {n: mean(r["validation"][str(n)]["seconds"] for r in det) for n in SIZES}
    return dict(model=name, parameters=det[0]["parameters"],
                default_tokens_s=round(tokens / mean(base)),
                deterministic_tokens_s=round(tokens / mean(times)),
                time_change_pct=round(100 * (mean(times)/mean(base)-1), 2),
                median_ms=round(1000 * median(times), 3),
                peak_allocated_MiB=round(max(r["peak_bytes"] for r in det)/2**20, 2),
                peak_reserved_MiB=round(max(r["reserved_bytes"] for r in det)/2**20, 2),
                checkpoint_ms=round(mean(checks)*1000, 3),
                checkpoint_bytes=det[0]["checkpoint_bytes"],
                **{f"validation_{n}_ms": round(v*1000, 3) for n, v in validation.items()},
                training_s=round(mean(times)*steps, 3),
                scheduled_s=round(mean(times)*steps + evaluations*(mean(checks)+validation[512]), 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    passes = [[read_pass(root, mode, reverse) for reverse in (False, True)]
              for mode in ("default", "deterministic")]
    for forward, reverse in passes:
        if list(forward) != list(reversed(reverse)):
            raise ValueError("Expected reversed order")
    rows = [summarize(name, [[p[name] for p in pair] for pair in passes]) for name in SHAPES]
    with (root / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for label, group in (("Stage 1", rows[:9]), ("Stage 2 additions", rows[9:]), ("Total", rows)):
        print(label, "minutes", round(sum(r["scheduled_s"] for r in group)*3/60, 2))
    for n in SIZES:
        print(n, "windows, minutes for 3531 evaluations",
              round(sum(r[f"validation_{n}_ms"] for r in rows)*107*3/60000, 2))


if __name__ == "__main__":
    main()
