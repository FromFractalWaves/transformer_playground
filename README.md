# Transformer Playground

An experimental environment for investigating transformer
architecture, learning dynamics, and representational geometry
through small-scale, controlled experiments.

## Research Questions

### [001 — Depth and Width](experiments/001_depth_width/README.md)

"I wonder how changing the dimensions or depth will change
how fast the model learns."

The [learning pilot](experiments/001_depth_width/PILOT.md) is complete.
The [training protocol](experiments/001_depth_width/PROTOCOL.md) is frozen.
[Stage 1](experiments/001_depth_width/stage1/README.md) and
[Stage 2](experiments/001_depth_width/stage2/README.md) are complete.
All 33 runs and 462 checkpoints passed verification.

[Quantitative results](experiments/001_depth_width/analysis/RESULTS.md) · [Figures](experiments/001_depth_width/analysis/figures/) · [Data and reproduction](experiments/001_depth_width/analysis/README.md)

At the 2.0 nats/token target, increasing width gave an earlier crossing
interval in all 18 adjacent-width comparisons. Increasing depth did so
in nine of 18, with nine overlapping intervals. These comparisons use
three paired replicates on TinyStories. Text generation remains separate.
