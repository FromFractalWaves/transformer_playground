# B2 baseline · replicate 11

![Validation loss in the first 100 updates and across the full run](baseline.png)

The baseline reached 0.84566 nats per token after 81,920,000 training tokens.
Validation loss fell from 5.11605 to 1.67637 during the 500 warmup updates.
It fell from 0.90528 to 0.84566 over the final 5,000 updates as the learning
rate decayed to zero. This single run cannot establish an optimal budget or
rank architectures.

The 810,112-parameter decoder ran in FP32 on an RTX 5080 Laptop GPU using
PyTorch 2.11.0+cu128. Training took 141.10 seconds (580,565 tokens/s).
Including evaluation and checkpoint writes, elapsed time was 144.08 seconds.
The dense estimate was 526.47 trillion training FLOPs. Timings exclude setup.
The [107 measurements](baseline.csv) use 128 fixed windows of 256 tokens each.

## Reproduction

From the repository root after [setup](../../SETUP.md), use a fresh output directory.

```bash
.venv/bin/python experiments/001_depth_width/train.py runs/b2-baseline --horizon 10000 --stop 10000 --replicate 11
.venv/bin/python experiments/001_depth_width/plot_baseline.py --run runs/b2-baseline
```

Omit the plot command's `--run` argument to render the checked-in CSV.
Local raw logs and metadata are in `runs/b2-baseline/{metrics.jsonl,run.json}`.
All 14 named checkpoints from `step-00000.pt` through `step-10000.pt` loaded
with finite weights. The raw files stay outside Git.

## Checks before the pilot

Pre-clipping gradient norms ranged from 1.061 to 5.511 (median 1.265).
All 10,000 updates triggered clipping at 1.0. Compare clipping rates across
pilot architectures before freezing the optimizer settings.

Resuming from step 250 through 500 in `runs/b2-replay` reproduced the sampler
state and learning rates. The first gradient norm difference occurred at
step 257. Maximum absolute differences were 0.01985 for training loss and
0.00315 for validation loss. The original run used default CUDA execution.
Do not assume bitwise reproducibility for its checkpoints.

Two independent replays from step 250 with `--deterministic` matched exactly
through step 500. Use the same execution mode throughout any comparison,
including resumed segments. The reported baseline timing uses default kernels.

A third deterministic replay stopped at step 400 and resumed to step 500.
The resumed losses, gradient norms, learning rates, final weights and sampler
state matched the continuous deterministic replay exactly. Local replay
directories are `runs/b2-deterministic-{a,b,c,d}` (two continuous runs,
then the two segments). This check covers this device and software build.
