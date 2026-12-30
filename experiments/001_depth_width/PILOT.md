# 008 · Learning pilot

At a candidate validation loss of **2.0 nats/token**, C3 needed the fewest
tokens, B2 took the least training time and A1 used the fewest estimated
FLOPs. The ranking depends on what resource we hold fixed.

![Validation loss against training tokens, seconds and estimated compute](pilot.png)

The dashed line marks 2.0. Time and compute axes are linear up to 1 and
logarithmic above it. Dots show measurements. Lines connect observations
without estimating when a target was reached.

## Observed target crossings

Each interval starts at the last evaluation above 2.0 and ends at the first
evaluation at or below 2.0. Bounds below are rounded. See the [measurements](pilot.csv)
for exact values.

| Model | Steps | Million tokens | Training seconds | Estimated trillion FLOPs |
|---|---:|---:|---:|---:|
| A1 | (700, 800] | (5.734, 6.554] | (6.15, 7.29] | (6.02, 6.89] |
| B2 | (300, 400] | (2.458, 3.277] | (4.40, 5.84] | (15.79, 21.06] |
| C3 | (200, 250] | (1.638, 2.048] | (11.41, 14.29] | (72.60, 90.75] |

All three models crossed 2.0 within 1,000 updates. This makes 2.0 a candidate
primary target for the production protocol. It was selected after inspecting
the pilot. The production protocol remains open.

## Equal training budget

| Model | Layers × width | Loss at 100 | Loss at 1,000 | Clipped updates | Train seconds | Peak allocated MiB |
|---|---|---:|---:|---:|---:|---:|
| A1 | 2 × 64 | 4.547 | 1.795 | 993 | 9.85 | 88.93 |
| B2 | 4 × 128 | 3.919 | 1.237 | 1,000 | 15.09 | 155.98 |
| C3 | 8 × 256 | 2.997 | 1.018 | 945 | 58.23 | 460.60 |

Each model saw 8,192,000 training tokens by step 1,000. Training time includes
sampling and updates and excludes validation, checkpointing and downtime.
Peak memory refers to the PyTorch CUDA allocator. All three fit microbatches
of eight. Clipping at 1.0 was frequent across all three models.

Both depth and width increase together here, so this pilot cannot isolate
their effects. Replicate 11 alone cannot establish consistency across seeds.
Time comparisons depend on this GPU and its load. All production models must
start from scratch.

## Procedure and verification

The initial 100 steps covered only one fifth of warmup. Only C3 had reached
3.0 by then. We extended the pilot through step 1,000 to observe learning
after warmup and identify a reachable target. The schedule retained a
10,000-step horizon, 500 warmup updates and peak learning rate 0.0003.
All models used deterministic CUDA FP32 and the same 512 validation windows.

Each extension resumed at step 50. Replayed losses, gradient norms and
learning rates matched the original steps 51–100 exactly, as did step-100
weights and sampler states. The analysis uses original steps 0–50 and
extension steps 51–1,000 once each. It checks every learning rate, the
validation indices, training sampler states at preserved checkpoints and
finite metrics. The CSV reports cumulative clipping counts and median
pre-clipping norms.

From the repository root, the following commands reproduce the pilot in
a fresh workspace with the pinned cache. The local raw logs and checkpoints
remain in the pilot and pilot-1000 directories under runs/001_depth_width.
Omit --root on the last command to plot the archived CSV alone.

```bash
.venv/bin/python experiments/001_depth_width/sweep.py pilot --execute
.venv/bin/python experiments/001_depth_width/extend_pilot.py
.venv/bin/python experiments/001_depth_width/analyze_pilot.py --root runs/001_depth_width
```
