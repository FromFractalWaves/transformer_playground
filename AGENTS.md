# Repository Instructions

## Philosophy

This repository is a scientific research environment for investigating transformer architectures and learning dynamics.

Prioritize correctness, reproducibility, interpretability, and simplicity over implementation speed.

## Implementation

- Prefer straightforward, readable PyTorch.
- Avoid unnecessary abstractions and dependencies.
- Keep reusable infrastructure separate from individual experiments.
- Explain nontrivial mathematical and architectural decisions.
- Do not silently change experimental parameters.

## Scientific Integrity

- Distinguish measured results from estimates and hypotheses.
- Preserve raw experimental results.
- Document deviations from experimental protocols.
- Never discard unsuccessful runs to improve reported results.
- Record assumptions and limitations.
- Do not modify frozen experimental protocols without approval.

## Workflow

- Follow the relevant experiment's README.md and PLAN.md.
- Work incrementally through defined milestones.
- Run relevant tests and inspect changes before reporting completion.
- Report unresolved issues and unexpected behavior.
- Obtain approval before launching full experimental sweeps.

## Education

The repository owner is actively learning transformer architecture and machine learning.

When explaining implementations, prioritize mathematical intuition, tensor dimensions, and the reasoning behind design decisions.