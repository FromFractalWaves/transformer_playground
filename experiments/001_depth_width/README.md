# Experiment 001 — Depth and Width

## Research Question

> I wonder how changing the dimensions or depth will change how fast the model learns.

## Objective

Investigate how transformer depth and embedding dimensionality affect learning dynamics, computational efficiency, and model performance.

Determine whether increasing either architectural dimension improves learning efficiency and whether an interaction exists between depth and width.

## Dataset

TinyStories will be used for training and validation.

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

Each configuration should be evaluated across multiple random seeds to account for initialization and sampling variability.

### Stage 2 — Parameter-Matched Comparison

Construct architectures with approximately equal parameter counts but different depth-to-width ratios.

This stage investigates whether the distribution of parameters influences learning efficiency independently of total parameter count.

## Measuring Learning

Learning efficiency will be evaluated against four independent measures of training progress:

- Optimizer steps
- Cumulative training tokens
- Cumulative estimated FLOPs
- Elapsed training time

The rate of learning can be approximated by the negative change in validation loss relative to training progress.

Both the rate of improvement and absolute validation loss will be considered.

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

## Limitations

Results obtained from small transformers trained on TinyStories may not generalize to larger models or more complex datasets.

A shared optimizer configuration may favor certain architectures. Additional experiments may be necessary to distinguish architectural limitations from optimization limitations.

## Results

Pending.

## Conclusions

Pending.