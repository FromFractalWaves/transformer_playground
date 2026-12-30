"""Verify matched B2 runs and export their validation and gradient measurements."""

import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).parent
RUNS = {1: "b2-baseline", 2: "b2-clip-2", 5: "b2-clip-5", None: "b2-clip-none"}


def inspect_run(threshold, folder):
    directory = Path("runs") / folder
    metadata = json.loads((directory / "run.json").read_text())
    config = metadata["config"].copy()
    if config.pop("clip") != threshold or metadata["resume"] is not None:
        raise ValueError(f"Unexpected treatment in {folder}")
    environment = metadata["environment"]
    controls = {k: metadata[k] for k in ("dataset", "seeds", "validation_starts", "parameters")}
    controls.update(config=config, deterministic=environment.get("deterministic", False),
                    hardware=environment["hardware"], torch=environment["torch"],
                    precision=environment["precision"], cuda=environment["cuda"])
    with (directory / "metrics.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream]
    if [r["step"] for r in rows] != list(range(10001)) or rows[-1]["tokens"] != 81920000:
        raise ValueError(f"Incomplete budget in {folder}")
    if not all(math.isfinite(v) for r in rows for v in r.values()):
        raise ValueError(f"Nonfinite metric in {folder}")
    controls["lr"] = [r["lr"] for r in rows[1:]]
    controls["samplers"] = []
    for step in config["milestones"]:
        state = torch.load(directory / f"step-{step:05d}.pt", weights_only=True, map_location="cpu")
        if state["step"] != step:
            raise ValueError(f"Checkpoint mismatch in {folder}")
        controls["samplers"].append(state["sampler"])
        if step == 0:
            initial = state["model"]
        tensors = list(state["model"].values())
        for moments in state["optimizer"]["state"].values():
            tensors.extend(moments.values())
        if not all(torch.isfinite(t).all() for t in tensors):
            raise ValueError(f"Nonfinite checkpoint in {folder} at {step}")
    return controls, initial, rows


def export(name, records):
    with (ROOT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def main():
    summary, measurements = [], []
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, layout="constrained")
    colors = ["#204e8a", "#d06017", "#087f72", "#863e9d"]
    for (threshold, folder), color in zip(RUNS.items(), colors, strict=True):
        controls, initial, rows = inspect_run(threshold, folder)
        valid = {r["step"]: r["validation_loss"] for r in rows if "validation_loss" in r}
        if threshold == 1:
            reference, weights, baseline = controls, initial, valid
        if controls != reference or len(valid) != 107 or valid.keys() != baseline.keys():
            raise ValueError(f"Unmatched training or validation settings in {folder}")
        if weights.keys() != initial.keys() or any(
            not torch.equal(weights[k], initial[k]) for k in weights
        ):
            raise ValueError(f"Different initialization in {folder}")
        label = str(threshold) if threshold else "Off"
        norms = np.array([r["grad_norm"] for r in rows[1:]])
        clipped = norms > threshold if threshold else np.zeros(len(norms), dtype=bool)
        summary.append(dict(clip=label, final_loss=valid[10000], best_loss=min(valid.values()),
                            best_step=min(valid, key=valid.get), clipped_updates=int(clipped.sum()),
                            last_clipped_step=int(np.flatnonzero(clipped)[-1]+1) if clipped.any() else "",
                            median_norm=np.median(norms), p99_norm=np.quantile(norms, .99),
                            max_norm=norms.max(), max_norm_step=norms.argmax()+1,
                            max_train_loss=max(r["train_loss"] for r in rows[1:])))
        for step, loss in valid.items():
            measurements.append(dict(clip=label, step=step, validation_loss=loss,
                                     delta_vs_baseline=loss-baseline[step]))
        if threshold is None:
            print("Unclipped updates above 5:", int((norms > 5).sum()))
        steps = list(valid)
        axes[0].plot(steps, list(valid.values()), color=color, label=f"Clip {label.lower()}")
        if threshold != 1:
            axes[1].plot(steps, [valid[s]-baseline[s] for s in steps], color=color)
        axes[2].plot(np.arange(100, 10001, 100), np.median(norms.reshape(-1, 100), axis=1),
                     color=color)
    export("clipping_summary.csv", summary)
    export("clipping_validation.csv", measurements)
    axes[0].legend(ncol=4, frameon=False)
    axes[1].axhline(0, lw=1, color=colors[0], linestyle="--")
    for ax, title in zip(axes, ("Validation loss (nats/token)",
                                "Difference from clip 1.0 (negative favors the alternative)",
                                "Median pre-clipping gradient norm per 100 updates")):
        ax.set_title(title, loc="left", fontsize=11)
        ax.grid(axis="y", alpha=.2)
        ax.spines[:].set_visible(False)
        ax.set_xlim(0, 10000)
    axes[-1].set_xlabel("Optimizer step")
    fig.suptitle("B2 gradient clipping comparison   /   TinyStories   /   replicate 11")
    fig.savefig(ROOT / "clipping.png", dpi=150)


if __name__ == "__main__":
    main()
