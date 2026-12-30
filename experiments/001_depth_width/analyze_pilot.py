"""Verify paired pilot segments and archive their measurements without duplicate steps."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
import torch

from sweep import build_jobs
from transformer_playground.training import learning_rate

HERE = Path(__file__).parent
COLORS = {"A1": "#00766c", "B2": "#315ea1", "C3": "#c14d18"}


def read_rows(folder):
    with (folder / "metrics.jsonl").open() as stream:
        return [json.loads(line) for line in stream]


def verify(root):
    plan = json.loads((root / "pilot/plan.json").read_text())
    reference = {}
    combined = {}
    for name, config in build_jobs("pilot", horizon=10000, validation_windows=512).items():
        initial = root / "pilot" / name / "attempt-0000"
        extension = root / "pilot-1000" / name
        for folder in (initial, extension):
            meta = json.loads((folder / "run.json").read_text())
            if meta["validation_starts"] != plan["validation_starts"] or len(meta["validation_starts"]) != 512:
                raise ValueError(f"Different validation windows for {name}")
        early, later = read_rows(initial), read_rows(extension)
        if len(early) != 101 or len(later) != 950:
            raise ValueError("Incomplete pilot")
        for original, replay in zip(early[51:], later[:50], strict=True):
            for key in ("step", "train_loss", "validation_loss", "lr", "grad_norm"):
                if original.get(key) != replay.get(key):
                    raise ValueError(f"{name} replay diverged on {key}")
        rows = early[:51] + later
        for step, row in enumerate(rows):
            if row["step"] != step or row["tokens"] != step * 8192:
                raise ValueError("Discontinuous metrics")
            if step and row["lr"] != learning_rate(config, step):
                raise ValueError("Schedule mismatch")
            if not all(math.isfinite(v) for v in row.values()):
                raise ValueError("Nonfinite measurement")
        for step in config.milestones:
            if step > 1000:
                continue
            folder = initial if step <= 50 else extension
            state = torch.load(folder / f"step-{step:05d}.pt", map_location="cpu", weights_only=True)
            if state["sampler"] != reference.setdefault(step, state["sampler"]):
                raise ValueError("Different training sampler states")
            del state
        combined[name.split("-")[0]] = rows
    return combined


def export(results):
    with (HERE / "pilot.csv").open("w", newline="") as stream:
        fields = ["model", "step", "tokens", "validation_loss", "train_seconds",
                  "estimated_flops", "elapsed_seconds", "peak_MiB", "clipped", "median_norm"]
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for name in COLORS:
            rows = results[name]
            norms = []
            peak = 0
            for row in rows:
                peak = max(peak, row["segment_peak_allocated_bytes"])
                if row["step"]:
                    norms.append(row["grad_norm"])
                if "validation_loss" in row:
                    writer.writerow(dict(model=name, **{k: row[k] for k in fields[1:7]},
                                         peak_MiB=round(peak/2**20, 2),
                                         clipped=sum(n > 1 for n in norms),
                                         median_norm=median(norms) if norms else ""))


def plot():
    with (HERE / "pilot.csv").open() as stream:
        measurements = list(csv.DictReader(stream))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharey=True)
    fig.subplots_adjust(left=.07, right=.98, top=.76, bottom=.19, wspace=.1)
    fig.text(.07, .9, "TinyStories    /    First 1,000 updates", size=17, weight="bold")
    fig.text(.07, .83, "Replicate 11    •    512 fixed validation windows    •    dots show evaluations")
    for model, color in COLORS.items():
        rows = [r for r in measurements if r["model"] == model]
        y = [float(r["validation_loss"]) for r in rows]
        for ax, field, scale in zip(axes, ("tokens", "train_seconds", "estimated_flops"), (1e6, 1, 1e12)):
            x = [float(r[field])/scale for r in rows]
            ax.plot(x, y, "o-", color=color, ms=3.5, lw=1.7, label=model)
    for ax, label in zip(axes, ("Training tokens (millions)", "Training seconds", "Estimated training TFLOPs")):
        ax.set_xlabel(label, labelpad=9)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.grid(axis="y", alpha=.25)
        ax.axhline(2, color="#576775", lw=.9, ls="--", zorder=1)
    axes[0].set_ylabel("Validation loss (nats/token)")
    axes[0].axvspan(0, 4.096, color="#eaf0f7", zorder=-1)
    axes[0].text(1, 5.05, "Warmup", fontsize=9)
    for ax in axes[1:]:
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xticks([0, 1, 10, 50] if ax is axes[1] else [0, 1, 10, 100])
        ax.xaxis.set_major_formatter("{x:g}")
        ax.minorticks_off()
    axes[2].legend(frameon=False, loc="upper right")
    fig.savefig(HERE / "pilot.png", dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Rebuild CSV from local pilot segments")
    args = parser.parse_args()
    if args.root:
        export(verify(args.root))
    plot()
