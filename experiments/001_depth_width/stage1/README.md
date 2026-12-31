# 010 · Stage 1 integrity record

All 27 production runs finished on the first attempt under the unchanged
[frozen protocol](../PROTOCOL.md) at revision
`f44d39a5c4864c0c6372991e095382a6987a92cc`. The launch log spans
2026-12-30 23:07:33 through 2026-12-31 00:56:33 UTC (109 minutes).
No failures, restarts or protocol deviations were recorded.

| Verified item | Count |
|---|---:|
| Architecture and replicate combinations | 27 |
| Optimizer updates | 270,000 |
| Training tokens | 2,211,840,000 |
| Scheduled validation measurements | 2,889 |
| Named checkpoints | 378 |

The [verification log](verification.jsonl) records each job. Checks covered
the ordered plan, dataset checksums, run configuration, seeds, fixed validation
indices, execution metadata, raw and consolidated metric agreement, continuous
steps, learning rates, finite measurements and validation cadence. Every
milestone loaded on CPU. The audit checked initial weights, model state,
optimizer tensors and step counts, and reproduced the sampler position.
The final latest.pt link for each job points to its step-10000.pt file.

The 6.8 GiB production directory is local under `runs/001_depth_width/stage1/`.
The original launch log, verification script, output and checksum manifest
are under `runs/001_depth_width/stage1-audit/`. Keep both directories.
The [checksum manifest](SHA256SUMS) covers 514 paths including final links,
excluding the empty lock file. It was generated after training and verified
by a second read. It provides a baseline for detecting later changes.

From the repository root, repeat the checks without writing to the run tree.

```bash
.venv/bin/python experiments/001_depth_width/stage1/verify_stage1.py
sha256sum --quiet --check experiments/001_depth_width/stage1/SHA256SUMS
```

This record covers integrity only. Stage 2, comparative analysis and prompt
generation remain separate.
