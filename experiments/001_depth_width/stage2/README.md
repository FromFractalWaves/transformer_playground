# 011 · Stage 2 and complete production inventory

The six additional runs finished on their first attempt under the unchanged
[frozen protocol](../PROTOCOL.md). The Stage 2 launch revision was
`360ed4b01127ab15726dbf52a19cc01a4ce75a9a`. The training code, runner, data
manifest and protocol matched the Stage 1 versions. The launch log spans
2026-12-31 01:34:32 to 02:03:33 UTC, or 29 minutes and 1 second.

The matched study uses D1 (1 layer, width 256, 832,256 parameters),
B2 (4 layers, width 128, 810,112 parameters) and D2 (16 layers, width 64,
799,808 parameters). Replicates 11, 22 and 33 each use the original
[Stage 1](../stage1/README.md) B2 run. These three runs count once.

| Verified inventory | Stage 1 | Stage 2 additions | Total |
|---|---:|---:|---:|
| Runs | 27 | 6 | 33 |
| Updates | 270,000 | 60,000 | 330,000 |
| Training tokens | 2,211,840,000 | 491,520,000 | 2,703,360,000 |
| Scheduled validation measurements | 2,889 | 642 | 3,531 |
| Named checkpoints | 378 | 84 | 462 |
| Checksummed paths | 514 | 115 | 629 |

No failures, restarts or protocol changes were recorded. The [Stage 2 audit](verification.jsonl)
checked raw metrics against consolidated records, execution metadata, data
checksums, fixed validation indices, schedules, checkpoint identities,
initialization, sampler positions, and finite model and optimizer tensors.
The same verifier reloaded the Stage 1 checkpoints and reproduced its original
audit log exactly. All 629 paths passed checksum verification. The Stage 2
[checksum manifest](SHA256SUMS) was created after training and independently
checked by rereading the files.

Raw runs and execution records remain local in `runs/001_depth_width/` under
`stage1/`, `stage2/`, `stage1-audit/` and `stage2-audit/`. Keep all four
directories. To repeat the read-only checks from the repository root, run

```bash
for stage in stage1 stage2; do
    .venv/bin/python experiments/001_depth_width/verify_production.py "$stage" || exit 1
    sha256sum --quiet --check "experiments/001_depth_width/$stage/SHA256SUMS" || exit 1
done
```

This record covers training and integrity checks. Comparative analysis,
full-split scoring and prompt generation remain separate.
