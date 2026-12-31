1. Build the animated architectural loss surface.
2. Build the corresponding learning velocity surface.
3. Visualize gradient norms throughout training across architectures.
4. Generate text from the preserved checkpoints.
5. Investigate activation-space geometry around the D1–B2 learning crossover.


# Experiment 001 — Exploratory Ideas

This document contains potential visualizations and secondary analyses derived from Experiment 001.

These ideas are not requirements for the primary experiment and should not delay implementation or modify the frozen experimental protocol.

## 1. Animated Architectural Loss Surface

Visualize the evolution of validation loss across architectural configurations.

### Dimensions

- X: Model width
- Y: Model depth
- Z: Validation loss
- Animation: Cumulative training tokens

### Objective

Observe how the architectural performance landscape evolves throughout training.

Investigate whether certain architectural configurations develop advantages during different stages of learning.

### Variations

- Animate against cumulative training tokens.
- Animate against estimated FLOPs.
- Animate against elapsed training time.
- Display individual seeds or mean performance.
- Display variability across seeds.

## 2. Learning Efficiency Topography

Construct topographic maps of architectural efficiency.

### Surface Values

- Training tokens required to reach target loss.
- Estimated FLOPs required to reach target loss.
- Elapsed time required to reach target loss.

### Objective

Identify regions of architectural space associated with efficient learning and investigate whether optimal configurations differ depending on the efficiency metric.

Architectures that do not reach the target must be explicitly marked rather than assigned fabricated crossing values.

## 3. Learning Velocity Surface

Visualize the rate of validation-loss improvement across architectural configurations throughout training.

Define learning velocity as:

r = −ΔL / Δt

Where L is validation loss and t is the selected measure of training progress.

Potential progress measures include training tokens, estimated FLOPs, and elapsed time.

Use finite differences between validation observations. Document any smoothing applied.

## 4. Architectural Sensitivity

Investigate how sensitive learning performance is to changes in architectural dimensions.

Approximate:

- Change in loss relative to width.
- Change in loss relative to depth.
- Interaction between width and depth.

Examine how these sensitivities evolve throughout training.

## 5. Interactive Learning Landscape

Develop a standalone interactive visualization using Plotly or an equivalent library.

Potential features:

- Rotatable 3D surfaces.
- Training-progress slider.
- Topographic contour view.
- Switchable progress metrics.
- Individual seed selection.
- Mean performance and variability.
- Parameter-count overlays.
- Hover information for measured configurations.

## Data Requirements

Preserve the following information for every run:

- Architecture identifier
- Model depth
- Model width
- Parameter count
- Replicate seed
- Optimizer step
- Cumulative training tokens
- Cumulative estimated FLOPs
- Cumulative training time
- Cumulative total elapsed time
- Validation loss
- Run completion status

These measurements should be available from the resolved configurations and existing training logs.

Preserve raw observations independently of generated visualizations.

## Scientific Limitations

The initial experiment samples only nine points in architectural space.

Interpolated surfaces are visual approximations, not measured performance at untested configurations.

Display measured points prominently and distinguish interpolation from observations.

Avoid extrapolation beyond the measured architectural domain.

When comparing architectures at equal compute or elapsed time, restrict comparisons to shared measurement ranges and document interpolation along the training-progress axis.

## Status

Exploratory. Implementation deferred until experimental data is available.