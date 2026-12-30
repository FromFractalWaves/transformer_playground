"""Plot the B2 baseline from the archived validation measurements."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter


def main():
    root = Path(__file__).parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Extract baseline.csv from a completed run")
    args = parser.parse_args()
    if args.run:
        metadata = json.loads((args.run / "run.json").read_text())
        config = metadata["config"]
        with (args.run / "metrics.jsonl").open() as stream:
            records = [json.loads(line) for line in stream]
        if (metadata["stop"], config["horizon"], config["replicate"], config["n_layers"],
                config["d_model"], metadata["parameters"]) != (10000, 10000, 11, 4, 128, 810112):
            raise ValueError("Expected the B2 baseline")
        if [r["step"] for r in records] != list(range(10001)):
            raise ValueError("Missing or duplicated steps")
        measured = [r for r in records if "validation_loss" in r]
        expected = sorted(set(range(0, 10001, 100)) | set(config["milestones"]))
        if [r["step"] for r in measured] != expected:
            raise ValueError("Unexpected validation schedule")
        with (root / "baseline.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(measured[0]), extrasaction="ignore",
                                    lineterminator="\n")
            writer.writeheader()
            writer.writerows(measured)
    with (root / "baseline.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    steps = [int(r["step"]) for r in rows]
    losses = [float(r["validation_loss"]) for r in rows]
    ink, teal = "#192c43", "#007969"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), width_ratios=[1, 1.7])
    fig.subplots_adjust(left=.085, right=.97, bottom=.17, top=.74, wspace=.25)
    fig.text(.04, .91, "TinyStories   /   B2 validation loss", size=18, weight="bold")
    fig.text(.04, .845, "4 layers   •   width 128   •   810,112 parameters   •   replicate 11   •   128 fixed validation windows")
    for ax, limit, title in zip(axes, (100, steps[-1]), ("First 100 updates", "Full training run")):
        n = steps.index(limit) + 1
        ax.set_title(title, loc="left", fontsize=11, weight="bold", pad=10)
        ax.plot(steps[:n], losses[:n], color=teal, lw=2, marker="o", ms=4 if limit == 100 else 2)
        ax.set_xlabel("Optimizer step", labelpad=8)
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.grid(axis="y", color="#dce4e8", lw=.8)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.margins(x=.04, y=.1)
        ax.annotate(f"{losses[n-1]:.3f}", (limit, losses[n-1]), xytext=(-4, 32 if limit == 100 else 12),
                    textcoords="offset points", ha="right", color=teal, weight="bold")
    axes[0].set_ylabel("Cross-entropy (nats per token)")
    axes[1].axvspan(0, 500, color="#e4eff9", zorder=-1)
    axes[1].text(670, 4.8, "Warmup ends at step 500", size=9)
    fig.savefig(root / "baseline.png", dpi=160)


if __name__ == "__main__":
    main()
