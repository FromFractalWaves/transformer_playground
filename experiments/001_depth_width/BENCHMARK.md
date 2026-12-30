# 007 · Hardware and validation benchmarks

**Allow about 2 hours 15 minutes** for the proposed 33 training runs including
scheduled validation and checkpoint saves. The estimate assumes 10,000 updates
per run, three replicates and reuse of the three Stage 1 B2 runs. It excludes
setup, interruptions, final full-split scoring and offline generation.
These short performance measurements do not count toward the learning pilot
or production results.

## Measured performance

All 11 architectures fit on the NVIDIA GeForce RTX 5080 Laptop GPU with the
same microbatch of eight sequences. Keep deterministic FP32, eight sequences
per microbatch and 512 validation windows for the pilot. The largest measured
training allocation was 461 MiB for C3 (486 MiB reserved). These numbers
measure PyTorch's CUDA allocator, excluding driver and other process memory.

| Model | Layers × width | Default tokens/s | Deterministic tokens/s | Median step ms | Peak MiB | Estimated min/run |
|---|---:|---:|---:|---:|---:|---:|
| A1 | 2 × 64 | 1,019,312 | 1,014,311 | 7.64 | 89 | 1.41 |
| A2 | 2 × 128 | 807,268 | 947,330 | 8.13 | 113 | 1.51 |
| A3 | 2 × 256 | 563,220 | 511,722 | 15.72 | 172 | 2.82 |
| B1 | 4 × 64 | 655,623 | 531,707 | 14.64 | 108 | 2.68 |
| B2 | 4 × 128 | 580,825 | 576,539 | 14.14 | 156 | 2.49 |
| B3 | 4 × 256 | 290,610 | 269,941 | 30.23 | 268 | 5.35 |
| C1 | 8 × 64 | 431,687 | 353,420 | 23.17 | 148 | 4.07 |
| C2 | 8 × 128 | 321,447 | 290,942 | 28.69 | 242 | 4.93 |
| C3 | 8 × 256 | 148,200 | 138,028 | 58.56 | 461 | 10.48 |
| D1 | 1 × 256 | 1,054,529 | 941,602 | 8.53 | 124 | 1.54 |
| D2 | 16 × 64 | 245,755 | 187,043 | 43.60 | 226 | 7.70 |

Step times and memory above refer to deterministic execution. D1 and D2
have similar parameter counts, but D1 processed about five times as many
tokens per second. Use shape-specific timing estimates.

## Estimated costs

For each shape, multiply the mean synchronized update duration by 10,000.
Add 107 times the sum of mean evaluation and checkpoint durations. With the
512-window setting this projects to 107.24 minutes for Stage 1 and 27.70
minutes for the two additional Stage 2 shapes. Across stages, training alone
accounts for 127.94 minutes, validation 6.36 minutes and writes 0.65 minutes.

| Windows | Tokens per evaluation | Projected minutes across 3,531 evaluations |
|---:|---:|---:|
| 128 | 32,768 | 1.59 |
| 256 | 65,536 | 3.14 |
| 512 | 131,072 | 6.36 |
| 1,024 | 262,144 | 12.71 |

The 512-window option costs about 4.8 minutes more than 128 across the
study. This benchmark measures overhead only. It does not establish the
statistical precision of a validation sample.

Default execution projects to 114.18 minutes of training alone. Deterministic
execution therefore took about 12% longer in aggregate. The two deterministic
passes separately project to 136.68 and 133.21 minutes including scheduled
overheads. These are short observations, not confidence bounds. For B1 the
slower pass took about 38% longer per update. Small per-shape differences
may reflect noise. Recheck sustained speed and thermals in pilot runs.

## Method and reproduction

PyTorch 2.11.0+cu128 ran on a GPU with 0% utilization and no active compute
jobs at the initial check. Each pass started in a fresh process. A fixed
shuffle (seed 1002) and its reverse balanced order. Each shape started from
replicate 11 on the pinned TinyStories cache, with the production update
function, clipping at 1.0 and a 10,000-step schedule. Discard the first ten
timings and measure the next 30 updates of 8,192 tokens each. Synchronize
CUDA around each update including sampling and transfers. Pool both passes
for aggregate throughput. All 11 deterministic pairs matched exactly on the
last measured training loss, gradient norm and four validation scores.

After training timings, each deterministic pass warmed up evaluation on 128
windows, then timed each size once using nested prefixes of the same fixed
starts. The second pass reversed size order. Each pass timed three temporary
checkpoint writes per shape, including serialization and replacement without
an explicit disk flush. No benchmark weights are retained.

From the repository root, regenerate the [summary](benchmarks/summary.csv)
from the archived raw measurements without running GPU work.

```bash
.venv/bin/python experiments/001_depth_width/summarize_benchmark.py experiments/001_depth_width/benchmarks
```

To repeat the GPU measurements, use a fresh output directory.

```bash
script=experiments/001_depth_width/benchmark.py
out=runs/007-repeat
.venv/bin/python "$script" "$out/default.jsonl" default
.venv/bin/python "$script" "$out/deterministic.jsonl" deterministic
.venv/bin/python "$script" "$out/deterministic-reverse.jsonl" deterministic --reverse
.venv/bin/python "$script" "$out/default-reverse.jsonl" default --reverse
.venv/bin/python experiments/001_depth_width/summarize_benchmark.py "$out"
```
