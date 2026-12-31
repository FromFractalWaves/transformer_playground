# Reproducing the quantitative analysis

Read the [results report](RESULTS.md) and [frozen protocol](../PROTOCOL.md).
Run commands from the repository root using the [locked environment](../../../SETUP.md).
The input directories under `runs/001_depth_width/` are read-only inputs to this
analysis. There is no training, generation or modification of checkpoints.

## Order of operations

1. The [production audit](../stage2/README.md) verified 33 completed runs and all 462 checkpoint files. To repeat that audit, follow the commands in its report. The analysis additionally verifies relevant files against both SHA-256 manifests on every extraction. It fails on a missing, failed, duplicated or incomplete production run rather than silently reporting a smaller sample.
2. Recompute the primary endpoint from scheduled logs before secondary work.
3. Reuse the 33 archived full-split measurements, or independently score the final models into a fresh file with the optional CUDA command below.
4. Compute all tables, then render figures. Rendering alone needs only the tracked CSVs, protocol file and Python environment.

```bash
a=experiments/001_depth_width/analysis
.venv/bin/python "$a/analyze.py" --primary-only
.venv/bin/python "$a/analyze.py"
MPLBACKEND=Agg .venv/bin/python "$a/figures.py"
.venv/bin/python -m pytest -q tests/test_analysis.py
```

To repeat full-split scoring independently, choose a new output path. The script refuses to overwrite an existing file. After an interruption, supply the same path with `--resume` to validate and skip completed records.

```bash
.venv/bin/python "$a/full_split.py" --output /tmp/experiment001-rescore.jsonl
```

The original scoring process exited with status 143 after 14 complete records and no Python traceback. The cause is unknown. The resumed process validated those records and checkpoint hashes before appending the 19 missing scores. This interruption affected separate inference only. The measured durations in the score file are per-model evaluation times, excluding checkpoint loading, setup and downtime.

## Data dictionary

CSV files use one header row. A model and seed identify one production run. Model names and layers × width follow [the study design](../README.md). D1 and D2 are the two additional shapes. B2 appears once per seed. Loss is mean cross-entropy in natural log units per predicted token.

| Files under [data/](data/) | Contents |
|---|---|
| primary, primary_summary | Primary 2.0 endpoint only. Individual records and three-seed endpoint statistics |
| targets, target_summary | All six targets including 2.0. One record per run and threshold, attainment counts and endpoint statistics |
| paired_targets, paired_target_summary | All 55 unordered architecture pairs × six targets × four progress axes. Differences are A minus B within replicate. Ordering counts and statistics across replicates |
| validation, curve_summary | All 3,531 scheduled scores, cumulative tokens, optimizer steps, training seconds, elapsed seconds and estimated cumulative FLOPs. Summary rows group by architecture and step |
| changes, change_summary | Decrease between consecutive scheduled scores and decrease per unit of each progress axis |
| phases, phase_summary | Same calculation for the wider intervals used in the rate plot |
| factorial, factorial_summary | Paired width contrasts (64 minus 256 at A, B, C), depth contrasts (2 minus 8 at widths 1, 2, 3), interaction (width_A minus width_C) |
| budget, budget_summary | Measurements at or below shared caps. Used budget and slack are in the units of the indicated axis |
| paired_budget, paired_budget_summary | Within-seed loss differences at the same caps |
| final, final_summary | Scheduled and full-split loss, evaluation seconds, training and elapsed seconds, aggregate tokens/s, estimated operations, median pre-clipping norm and fraction exceeding 1.0 |
| paired_final, paired_final_summary | Within-seed differences in scheduled and full-split loss |
| full_split.jsonl | One record per final checkpoint with full-split score, duration, target count, batch, device, PyTorch build and checkpoint SHA-256 |

For an interval, `lo` means the preceding observation and `hi` the first qualifying observation. The loss columns are the values at these times. For status `budget`, the low endpoint is the last observation and the high endpoint is blank. A blank is never a zero. Missing complete-group statistics remain blank. An initial hit has only the observed step-zero endpoint. No initial hits or training failures occurred here.

The order fields distinguish resolved pairs from overlapping intervals and unresolved censoring. One-sided differences are possible when only one run attained. A missing bound remains blank. Summaries of differences between first-observed endpoints require three complete matched differences. SD always uses divisor two for three seeds. Times and estimated operations are never used to invent an unmeasured validation loss.

The six figure pairs in [figures/](figures/) use embedded TrueType fonts in vector PDF and 300-dpi PNG previews. Source scripts use only the repository environment.
