# Experiment 001 · How depth and width affect learning speed

**C3 (8 layers, width 256) reached the primary target in the earliest observed token interval on all three seeds.** Its loss was above 2.0 at 1,638,400 tokens and at or below 2.0 at 2,048,000 tokens. B3 shared that interval on seed 33. The evaluation schedule cannot resolve which crossed first in that pair.

The answer changes with the resource. A1 required the least estimated arithmetic to reach 2.0. D1 had the shortest mean training time to the first qualifying evaluation. Among models near 810,000 parameters, D1 learned fastest to 2.0 but **B2 finished with the lowest loss**. These are descriptive comparisons under one training recipe.

## 1 · Primary outcome — training tokens to 2.0

The [frozen protocol](../PROTOCOL.md) specified this target after the pilot. All 33 fresh production runs attained it. No baseline, pilot or benchmark measurements enter the comparisons. Seeds 11, 22 and 33 identify paired replicates. The Stage 2 comparison reuses the original three B2 runs once.

![Target intervals for all models and seeds across three resource measures](figures/primary.png)

[Vector figure](figures/primary.pdf) · [All seed intervals](data/primary.csv) · [Endpoint means and sample SDs](data/primary_summary.csv)

The table gives optimizer step intervals **(previous, first qualifying]**. Multiply either endpoint by 8,192 for tokens. The last column summarizes the **upper endpoints** in millions of tokens, mean ± sample SD. It measures when attainment was observed. A zero SD means the evaluation indices coincided. It says nothing about variation within an interval.

| Model | Layers × width | Seed 11 | Seed 22 | Seed 33 | First observed, M tokens |
|---|---:|---:|---:|---:|---:|
| A1 | 2 × 64 | (700,800] | (700,800] | (700,800] | 6.554 ± 0.000 |
| A2 | 2 × 128 | (400,500] | (300,400] | (400,500] | 3.823 ± 0.473 |
| A3 | 2 × 256 | (250,300] | (250,300] | (250,300] | 2.458 ± 0.000 |
| B1 | 4 × 64 | (600,700] | (600,700] | (600,700] | 5.734 ± 0.000 |
| B2 | 4 × 128 | (300,400] | (300,400] | (300,400] | 3.277 ± 0.000 |
| B3 | 4 × 256 | (250,300] | (250,300] | (200,250] | 2.321 ± 0.236 |
| C1 | 8 × 64 | (600,700] | (600,700] | (500,600] | 5.461 ± 0.473 |
| C2 | 8 × 128 | (300,400] | (300,400] | (300,400] | 3.277 ± 0.000 |
| C3 | 8 × 256 | (200,250] | (200,250] | (200,250] | 2.048 ± 0.000 |
| D1 | 1 × 256 | (250,300] | (250,300] | (250,300] | 2.458 ± 0.000 |
| D2 | 16 × 64 | (500,600] | (500,600] | (500,600] | 4.915 ± 0.000 |

### What the paired intervals resolve

- **Width.** In all 18 adjacent-width comparisons (two width increases × three depths × three seeds), the wider model's upper endpoint was at or before the narrower model's exclusive lower endpoint.
- **Depth.** Across 18 adjacent-depth comparisons, the deeper model had an earlier interval in nine and overlapping intervals in nine. At width 128, B2 and C2 shared (300,400] on every seed. There is no evidence from these intervals that one crossed sooner than the other.
- **C3 versus B3.** C3 was earlier on seeds 11 and 22. On seed 33 their bounds coincide. The mean paired B3 minus C3 difference in first-observed tokens was 0.273 ± 0.236 million. The mean of the three paired lower and upper difference bounds spans −0.137 to +0.683 million. Even the sign of the mean underlying time difference is unresolved at this cadence.
- **C3 versus A1.** On every seed the reported intervals imply a difference of between 3.6864 and 4.9152 million tokens in favor of C3. This comparison changes both depth and width.

For two interval observations A and B, the difference lies between lower(A) − upper(B) and upper(A) − lower(B), with both bounds open. The records also give upper(A) − upper(B) as a separate observed statistic. No midpoint, smoothing or interpolation enters target detection. An unobserved earlier dip and rebound cannot be ruled out. Intervals follow the protocol's first-observed convention.

[Paired measurements](data/paired_targets.csv) · [Paired summaries](data/paired_target_summary.csv)

## 2 · Other resource measures at the primary target

| Resource | Lowest mean first observation | Mean ± SD | What the intervals show |
|---|---|---:|---|
| Tokens | C3 | 2.048 ± 0.000 million | Shares the earliest interval once with B3 |
| Estimated operations | A1 | 6.885 ± 0.000 trillion | (6.025, 6.885] trillion on all seeds, earlier than every alternative |
| Training seconds, all models | D1 | 3.003 ± 0.055 | Earlier than A2 on seeds 11 and 33, overlapping on 22 |
| Training seconds, Stage 1 grid | A2 | 3.831 ± 0.457 | Overlaps A3 on two seeds |

The paired difference in first-observed time for A2 minus D1 was 0.828 ± 0.404 seconds. C3 took 14.722 ± 0.035 seconds to the first qualifying evaluation, despite using the fewest tokens. Training time includes sampling, transfers and optimization. It excludes validation and checkpoint writes. The dense estimate counts full-square attention, including work that a causal kernel may skip. It is not a GPU utilization measurement.

## 3 · Secondary targets and non-attainment

![How many of three seeds ever attained each target](figures/attainment.png)

[Vector figure](figures/attainment.pdf) · [All 198 run–target records](data/targets.csv) · [Attainment and complete-endpoint statistics](data/target_summary.csv)

| Secondary loss target | Attained | Right-censored | Non-attaining runs |
|---:|---:|---:|---|
| 3.0 | 33/33 | 0 | None |
| 1.5 | 33/33 | 0 | None |
| 1.2 | 31/33 | 2 | A1 seeds 11 and 33 |
| 1.0 | 27/33 | 6 | A1 and B1, all seeds |
| 0.9 | 18/33 | 15 | A1, A2, B1, C1 and D1, all seeds |

Every censoring event is budget exhaustion at 10,000 updates. No run failed or qualified at initialization. For example, A1 seed 22 reached 1.2 in (7,700, 7,800] steps. The other two A1 seeds were still above target at the end. No A1 mean time to 1.2 is reported. Missing upper bounds stay empty. A censored observation is retained with its last measured budget as a lower bound.

At 1.5, B3 and C3 shared (300,400] on every seed. At 1.0, C3 qualified in (1,000,1,100] and B3 in (1,200,1,300] on every seed. This separation would be missed by reporting only the primary target.

## 4 · Learning trajectories and paired changes

![All seed trajectories by depth, width and resource](figures/curves.png)

[Vector figure](figures/curves.pdf) · [Scheduled measurements](data/validation.csv) · [Curve summaries](data/curve_summary.csv)

Each run contributes 107 observations on the same 512 windows. The first panel's step scale is equivalent to its token scale because batch size is fixed. Compare curves only where both have support. The axes share scales across rows, and records include step zero even where the log axis cannot display it.

![Mean decrease in validation loss per million tokens across training intervals](figures/rates.png)

[Vector figure](figures/rates.pdf) · [All consecutive changes](data/changes.csv) · [Displayed intervals](data/phases.csv)

The signed improvement rate is the earlier loss minus later loss divided by progress. From initialization to step 100, the mean decrease per million tokens was 2.664 for C3 and 0.754 for A1. Over steps 500–1,000 the corresponding values were 0.071 and 0.137. The smaller model then improved faster from a higher loss. Over steps 7,500–10,000 the rates fell to 0.00080 and 0.00060. The schedule approaches zero learning rate at the endpoint. A small late slope alone cannot establish convergence.

The seven displayed intervals are a post hoc grouping of shared evaluations for readability. The predefined adjacent-interval results include every rise and fall without smoothing and give changes per step, token, estimated FLOP and training second.

## 5 · Final scheduled and full-split loss

The best mean at the fixed 81.92-million-token budget was C3. Across the three matched seeds, C3's scheduled loss was 0.05585 ± 0.00052 below B3 and 0.53306 ± 0.00504 below A1. Its full-split loss was 0.05609 ± 0.00108 below B3. The mean ranking of all 11 architectures was unchanged by full-split scoring.

![Final loss by model and within-run differences from the full split](figures/final.png)

[Vector figure](figures/final.pdf) · [Per-seed endpoints](data/final.csv) · [Summary](data/final_summary.csv) · [Independent scoring records](data/full_split.jsonl)

Losses are in nats/token. Values are mean ± sample SD over three training replicates. Times are seconds per run. Elapsed includes scheduled validation and checkpointing. The last column is the percentage of updates whose recorded pre-clipping norm exceeded 1.0, averaged over seeds.

| Model | Scheduled loss | Full-split loss | Training s | Elapsed s | Above 1.0 |
|---|---:|---:|---:|---:|---:|
| A1 | 1.1989 ± 0.0080 | 1.1962 ± 0.0072 | 87.8 ± 4.1 | 93.1 ± 4.1 | 99.92% |
| A2 | 0.9485 ± 0.0042 | 0.9461 ± 0.0047 | 89.1 ± 2.7 | 94.8 ± 2.8 | 100.00% |
| A3 | 0.8042 ± 0.0060 | 0.8010 ± 0.0058 | 160.5 ± 0.3 | 171.1 ± 0.4 | 24.73% |
| B1 | 1.0215 ± 0.0122 | 1.0195 ± 0.0138 | 143.2 ± 1.3 | 151.5 ± 1.3 | 100.00% |
| B2 | 0.8334 ± 0.0021 | 0.8295 ± 0.0026 | 152.8 ± 3.7 | 161.9 ± 3.7 | 100.00% |
| B3 | 0.7217 ± 0.0034 | 0.7168 ± 0.0036 | 302.1 ± 0.9 | 321.5 ± 1.0 | 12.50% |
| C1 | 0.9231 ± 0.0071 | 0.9198 ± 0.0070 | 251.4 ± 4.0 | 265.7 ± 3.9 | 100.00% |
| C2 | 0.7643 ± 0.0010 | 0.7593 ± 0.0011 | 275.3 ± 0.4 | 291.5 ± 0.3 | 54.49% |
| C3 | 0.6659 ± 0.0030 | 0.6607 ± 0.0026 | 589.8 ± 0.6 | 626.9 ± 0.6 | 9.54% |
| D1 | 0.9575 ± 0.0030 | 0.9561 ± 0.0018 | 90.9 ± 1.4 | 97.4 ± 1.3 | 96.23% |
| D2 | 0.8744 ± 0.0028 | 0.8723 ± 0.0034 | 456.0 ± 1.9 | 481.7 ± 2.0 | 100.00% |

**Scoring method.** The training curves use the same 512 fixed validation windows (131,072 targets) for every evaluation. The separate final pass used each final model in deterministic FP32 evaluation mode with gradients disabled. It traversed the validation stream from index zero in blocks of 256 shifted targets, resetting context at each block, keeping EOS and crossing story boundaries. Each model scored 75,048 complete blocks plus 19 final targets without padding, or 19,212,307 predictions exactly once. The first token lacks a predecessor. We accumulated token losses in float64 and divided by the target count. A batch contained up to 128 blocks.

Full-split loss was lower in 32 of 33 runs. The per-run difference (full minus scheduled) ranged from −0.00543 to +0.00079. Both scores come from the same split with different window selection and context boundaries. This is a coverage check, not an independent test set. It did not change any attainment decisions.

**Time accounting.** All production logs sum to 129.95 minutes of training and 137.86 minutes including scheduled overhead. The separate full-split scoring calls took 449.95 seconds combined. The inference process stopped after saving 14 models (exit 143, no traceback). The cause is unknown. The recovery checked the saved records and checkpoint hashes, preserved all 14 scores byte for byte and scored the remaining 19. No production run was restarted or modified.

### Width and depth together

At step 10,000, increasing width from 64 to 256 reduced scheduled loss by 0.3947 ± 0.0020 at two layers, 0.2998 ± 0.0114 at four, and 0.2572 ± 0.0080 at eight. Increasing depth from two to eight layers reduced loss by 0.2758 ± 0.0109 at width 64, 0.1841 ± 0.0037 at 128 and 0.1384 ± 0.0030 at 256.

The plan calls for examining interaction. As a descriptive contrast, subtract the width benefit at eight layers from the width benefit at two. The three seed contrasts were 0.1319, 0.1328 and 0.1477, averaging **0.1375 ± 0.0089**. The benefit of widening was smaller at greater depth on this loss scale. The precise difference-of-differences contrast was chosen during analysis. It does not establish a mechanism.

[Paired factorial contrasts](data/factorial.csv) · [Summary by step](data/factorial_summary.csv)

## 6 · The parameter-matched comparison

![Matched learning curves and within-seed differences from B2](figures/matched.png)

[Vector figure](figures/matched.pdf) · [Paired final measurements](data/paired_final.csv) · [Paired summary](data/paired_final_summary.csv)

**D1 led early.** With 832,256 parameters in one layer of width 256, D1 reached 2.0 in (250,300] steps in every replicate. B2 (810,112 parameters) reached it in (300,400], and D2 (799,808 parameters) in (500,600]. D1 required fewer tokens, less training time and fewer estimated operations to reach this target than either alternative, with separated intervals on each seed.

**B2 finished ahead.** D1 had lower validation loss than B2 on all seeds at step 500. B2 had lower loss on all seeds by step 1,000. At 10,000 updates, mean paired scheduled loss was 0.1241 ± 0.0012 lower for B2 than D1 and 0.0410 ± 0.0008 lower for B2 than D2. All three B2 and D2 seeds reached 0.9, while no D1 seed did. At the final budget, the intermediate model had the lowest observed loss of these three parameter allocations. The experiment did not search all allocations.

## 7 · Equal-budget comparisons

The protocol specifies comparison at equal budgets. **The particular caps and reporting rule below are post hoc descriptive choices.** For each axis, take 10%, 50% and 100% of the smallest final budget among the 33 runs. At each cap, take the last scheduled measurement at or below it. No score is carried forward as a measurement at the exact cap. A model can leave budget unused, especially early. The CSV reports actual usage and slack for every run. Steps scale exactly with tokens.

| Budget axis | 10% cap | 50% cap | 100% cap |
|---|---|---|---|
| Training tokens | 8.192M · C3 1.0140 | 40.96M · C3 0.7341 | 81.92M · C3 0.6659 |
| Estimated FLOPs | 8.607T · A1 1.7768 | 43.034T · A2 1.2177 | 86.067T · A2 1.0713 |
| Training time | 8.308 s · D1 1.3253 | 41.541 s · A3 0.9499 | 83.081 s · A3 0.8595 |

Each cell lists the cap and the lowest three-seed mean scheduled loss observed under that rule. T denotes trillion operations. At the 83.081-second cap, A3 used 82.05 seconds on average. Its mean paired difference from B3 was −0.0011 ± 0.0086 nats/token. The differences were +0.0017, −0.0107 and +0.0059, so two seeds favored B3. The mean alone is not a reliable basis for choosing between them. At the largest common compute cap, A2's mean paired difference from B2 was −0.0187 ± 0.0075.

[Actual usage per seed](data/budget.csv) · [Budget means and SDs](data/budget_summary.csv) · [Paired differences](data/paired_budget.csv) · [Paired summaries](data/paired_budget_summary.csv)

## 8 · Statistical uncertainty and limitations

- **Units of replication.** Three training replicates per shape, not 107 independent validation trials. Within a replicate, architectures received identical ordered training windows. Each seed controls separate sampling and initialization streams. Pairing compares like data sequences, not identical weights across differently shaped models.
- **Variation.** Each ± reports sample SD across seeds (divisor two). For differences, subtract within each seed first. These are neither confidence intervals nor estimates of generalization across datasets. The 55 pairings share replicates and architectures. No significance tests or population-level superiority claims are made.
- **Measurement resolution.** Overlapping brackets cannot establish order. Timings vary with the GPU, kernel execution and runtime load. Stage 2 ran later than Stage 1. Pairing does not remove this timing confound. Estimated FLOPs use the frozen dense formula, excluding optimizer work, elementwise operations and causal-kernel savings.
- **Scope.** The grid changes parameter count with depth and width. The three matched architectures reduce this confounding but differ in head count, depth and compute. All share a schedule chosen with pilot information, including replicate 11 and the same validation windows. This limits claims about optimal tuning and new-data performance. Results concern small character decoders on TinyStories.

## 9 · Interpretation and open explanations

**Interpretation.** For a fixed token budget in this grid, width consistently helped early attainment and both dimensions helped final loss. At nearly equal parameter count, early attainment and final loss favored different allocations. A training budget therefore needs a specified resource and loss target before a model choice is meaningful.

**Exploratory diagnostic.** Clipping frequency differed sharply despite a shared threshold. For example, B2 exceeded 1.0 on every update and C3 on 9.54%. These are trajectory summaries. The production design did not randomize clipping thresholds.

**Speculation.** More sequential blocks may increase execution overhead. Differences in the gradient distribution may also change how often clipping rescales updates. Separating those explanations would require profiling and controlled optimizer comparisons across shapes. These data cannot identify either as the cause of the observed ranking.

## Reproducibility

The training code and [frozen protocol](../PROTOCOL.md) were unchanged. The [Stage 1](../stage1/README.md) and [Stage 2](../stage2/README.md) audits cover all 33 runs, including 330,000 updates and 462 named checkpoints. See [commands, data dictionary and recovery details](README.md) for scripts, CSV conventions and figures. No text generation is included.
