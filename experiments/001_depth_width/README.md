# Experiment 001 — Depth and Width

## Research Question

> I wonder how changing the dimensions or depth will change how fast the model learns.

## Objective

Investigate how transformer depth and embedding dimensionality affect learning dynamics, computational efficiency, and model performance.

Determine whether increasing either architectural dimension improves learning efficiency and whether an interaction exists between depth and width.

## Dataset

Use the [pinned TinyStories splits](manifest.json) with 174 training characters, an end-of-story token and an unknown token. Each character is one Unicode code point.

All models will use identical dataset splits, tokenization, and data sampling procedures to ensure comparability.

## Independent Variables

- **Depth (`n_layers`):** Number of transformer blocks.
- **Width (`d_model`):** Dimensionality of the residual stream.

## Controlled Variables

- Training dataset
- Validation dataset
- Tokenizer
- Context length
- Batch size
- Optimizer
- Learning rate schedule
- Training token budget
- Positional encoding
- Activation function
- Feedforward expansion ratio
- Attention head dimensionality
- Weight initialization procedure
- Numerical precision

## Dependent Variables

- Training loss
- Validation loss
- Parameter count
- Training throughput
- Elapsed training time
- Estimated computational cost (FLOPs)
- Gradient norms

## Experimental Design

### Stage 1 — Independent Architectural Scaling

Train models across a grid of depth and width configurations.

| Depth / Width | 64 | 128 | 256 |
|---|---|---|---|
| 2 | A1 | A2 | A3 |
| 4 | B1 | B2 | B3 |
| 8 | C1 | C2 | C3 |

Run each configuration with replicates 11, 22 and 33. Within a replicate, use identical training windows in identical order across architectures. Randomize architecture execution order separately from sampling.

### Stage 2 — Parameter-Matched Comparison

Compare three architectures with approximately equal parameter counts and different depth-to-width ratios. Counts use the 176-token vocabulary and tied embeddings.

| Layers | Width | Trainable parameters | Difference from B2 |
|---:|---:|---:|---:|
| 1 | 256 | 832,256 | +2.73% |
| 4 | 128 | 810,112 | Reference |
| 16 | 64 | 799,808 | −1.27% |

The 16-layer model gives a wider range of depths while staying within 2% of B2. Matching parameter counts does not guarantee equal representational capacity or compute cost.

This stage investigates whether the distribution of parameters influences learning efficiency independently of total parameter count.

## Measuring Learning

Learning efficiency will be evaluated against four measures of training progress. Steps and tokens are proportional at fixed batch size.

- Optimizer steps
- Cumulative training tokens
- Cumulative estimated FLOPs
- Elapsed training time

The rate of learning can be approximated by the negative change in validation loss relative to training progress.

The primary comparison is tokens to a validation loss at or below 2.0 nats per token, selected after the pilot and fixed in the [training protocol](PROTOCOL.md). Report the previous evaluation and first observed crossing. Retain runs that never reach the target as right-censored. Also compare absolute validation loss at equal budgets.

### Timing and validation

Benchmark training throughput for all nine Stage 1 architectures. Use A1, B2 and C3 for the extended learning pilot. Keep benchmark and pilot results separate from production.

Report training time including data loading and updates, and total elapsed time including validation and checkpoint writes. Use training time for wall-clock learning curves. Use the same saved validation windows for all production curves, 512 windows of 256 tokens. Report final full-split loss separately using the [evaluation procedure](PLAN.md#post-training-quantitative-analysis).

## Hypotheses

- Increasing width may improve learning efficiency per training token.
- Increasing depth may improve representational capacity but introduce optimization difficulties.
- Depth and width may interact nonlinearly.
- Models with similar parameter counts may exhibit different learning dynamics.
- The most computationally efficient architecture may differ from the most data-efficient architecture.

## Analysis

Generate the following comparisons:

- Validation loss versus training steps
- Validation loss versus training tokens
- Validation loss versus FLOPs
- Validation loss versus elapsed time
- Learning rate of improvement throughout training
- Final validation loss across architectural configurations
- Variation across random seeds

### Deferred qualitative analysis

Both stages are complete and all initialization and milestone checkpoints are verified. The separate [text generation plan](GENERATION.md) describes a future comparison of continuations.

## Limitations

Results obtained from small transformers trained on TinyStories may not generalize to larger models or more complex datasets.

A shared optimizer configuration may favor certain architectures. Additional experiments may be necessary to distinguish architectural limitations from optimization limitations.

## Results

The [B2 baseline](BASELINE.md) and [gradient clipping comparison](CLIPPING.md) informed the frozen settings. The [learning pilot](PILOT.md) compares A1, B2 and C3 on one replicate. The [implementation plan](PLAN.md) tracks the production stages. [Stage 1 training and integrity verification](stage1/README.md) are complete. [Stage 2 and the full production inventory](stage2/README.md) are verified.

[Quantitative report](analysis/RESULTS.md) · [Primary intervals](analysis/figures/primary.pdf) · [Learning curves](analysis/figures/curves.pdf) · [Full results and reproduction](analysis/README.md)

All 33 runs reached 2.0 nats/token. C3 (8 × 256) reached the earliest observed bracket on all three replicates, between 1,638,400 and 2,048,000 training tokens. B3 was in that same bracket for seed 33. A1 had the lowest estimated compute to target. D1 had the lowest mean first-observed training time.

At the 81.92-million-token budget, C3 had the lowest scheduled loss (0.6659 ± 0.0030) and full-split loss (0.6607 ± 0.0026). Values are mean ± sample SD over three training replicates.

## Conclusions

At fixed depth, every adjacent increase in width produced an earlier interval to 2.0 on every seed. Increasing depth gave an earlier interval in half of the paired comparisons, with the rest unresolved. In the parameter-matched group D1 learned fastest to 2.0, while B2 finished with the lowest loss. These findings concern the tested grid and shared optimization settings.
