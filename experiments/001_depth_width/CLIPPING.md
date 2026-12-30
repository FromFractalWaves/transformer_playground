# B2 gradient clipping comparison

Replicate 11 used 10,000 updates and 81.92 million tokens per condition.
The existing [baseline](BASELINE.md) achieved the lowest final validation loss.
Keep 1.0 as the pilot candidate. This comparison leaves the production choice open.

| Global norm limit | Final nats/token | Updates clipped | Median norm | 99th percentile | Peak norm |
|---|---:|---:|---:|---:|---:|
| 1.0 | 0.84566 | 10,000 | 1.265 | 3.331 | 5.511 |
| 2.0 | 0.85249 | 945 | 1.347 | 3.374 | 8.976 |
| 5.0 | 0.85866 | 4 | 1.426 | 3.203 | 6.827 |
| Off | 0.86014 | 0 | 1.424 | 3.190 | 7.732 |

Norms are measured before clipping. At step 250 the unclipped run was
0.15744 nats/token above the baseline. That gap narrowed to 0.01448 by the end.
Threshold 2.0 last triggered at step 1,845. Threshold 5.0 triggered only at
steps 268, 269, 287 and 327. All four peak norms occurred during warmup.
The unclipped run exceeded 5.0 five times and completed without numerical failure.

All 40,000 updates had finite logged metrics. Model and AdamW state tensors
were finite at all 56 named checkpoints. Initial weights matched exactly.
The comparison verified matching data identity, seeds, validation indices,
learning rates, batch settings and sampler states at every saved milestone.
All runs used the baseline's default CUDA execution mode, which can introduce
numerical drift. One replicate cannot establish the robustness of the ranking
across initializations or architectures.

![Validation loss, paired loss differences and gradient norms](clipping.png)

[Summary](clipping_summary.csv) · [All validation measurements](clipping_validation.csv)

## Reproduction

Use the existing baseline and fresh output paths for the three alternatives.
Each directory retains its run metadata, JSONL log and checkpoints outside Git.

```bash
for clip in 2 5 none; do
    .venv/bin/python experiments/001_depth_width/train.py runs/b2-clip-$clip --horizon 10000 --stop 10000 --replicate 11 --clip "$clip"
done
OMP_NUM_THREADS=1 .venv/bin/python experiments/001_depth_width/compare_clipping.py
```
