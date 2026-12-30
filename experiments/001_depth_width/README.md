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

The primary comparison is tokens to a validation-loss target selected after the pilot and fixed before production. Report the previous evaluation and first observed crossing. Retain runs that never reach the target as right-censored. Also compare absolute validation loss at equal budgets.

### Timing and validation

Benchmark training throughput for all nine Stage 1 architectures. Use A1, B2 and C3 for the extended learning pilot. Keep benchmark and pilot results separate from production.

Report training time including data loading and updates, and total elapsed time including validation and checkpoint writes. Use training time for wall-clock learning curves. Use the same saved validation windows for all production curves, provisionally 512 windows of 256 tokens. Report final full-split loss separately using the [evaluation procedure](PLAN.md#6-pilot-and-freeze-the-protocol).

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

### Qualitative analysis of checkpoint generations

How do the stories models generate change as validation loss falls? Validation loss remains the primary quantitative measure. As a secondary analysis, compare continuations from different architectures at the same training step and at similar validation losses.

After training, load every preserved checkpoint for every architecture and training seed, including initialization. Run generation separately so it cannot affect training time or the sequence of training windows. For the proposed 10,000-step budget, compare steps 0, 1, 5, 10, 25, 50, 100, 250, 500, 1,000, 2,500, 5,000, 7,500 and 10,000.

Use the same ten prompts throughout the experiment.

| Probe | Exact input |
|---|---|
| Story opening | `Once upon a time,` |
| Character introduction | `There was a little girl named` |
| Dialogue | `Mommy said, "` |
| Cause and effect | `The boy started crying because` |
| Physical events | `The glass fell off the table and` |
| Emotions | `She was very happy because` |
| Counting | `One, two, three,` |
| Repetition | `The cat sat on the mat. The cat` |
| Narrative consistency | `Tom had a red ball. He gave it to` |
| Unconditional generation | End-of-story token only |

For each prompt, generate one greedy continuation and three sampled continuations at temperature 0.8 without top-k or top-p filtering. Reuse the same three sampling seeds across checkpoints and models, independently of training seeds. Use a sliding context of 256 tokens and stop at the end-of-story token or 256 new characters, whichever comes first.

Save all 40 continuations per checkpoint with the architecture, training seed, step, validation loss, prompt, decoding settings and sampling seed where applicable. Compare word formation, spacing, punctuation, sentence structure, repetition and narrative consistency across samples. Fluent completions alone do not establish reasoning ability.

## Limitations

Results obtained from small transformers trained on TinyStories may not generalize to larger models or more complex datasets.

A shared optimizer configuration may favor certain architectures. Additional experiments may be necessary to distinguish architectural limitations from optimization limitations.

## Results

The [B2 baseline](BASELINE.md) and [gradient clipping comparison](CLIPPING.md) informed the provisional settings. The [learning pilot](PILOT.md) compares A1, B2 and C3 on one replicate. The [implementation plan](PLAN.md) tracks the production stages. Production results are pending.

## Conclusions

Pending.
