# Experiment 001 · Frozen training protocol v1

Frozen at milestone 009 after the [pilot](PILOT.md) and before any production
training. Changes require explicit approval and a documented version change.
The [machine-readable settings](protocol.json) record both ordered job lists,
architectures, seeds, validation starts, data checksums and training settings.
Freezing this protocol does not authorize a sweep.

## Question and primary outcome

Which architecture needs the fewest training tokens to reach validation
cross-entropy **at or below 2.0 nats per token**? All three pilot models
reached this threshold within 1,000 updates. The target was selected using
the pilot. Only fresh production runs count toward the comparison.

For each replicate, report the interval from the preceding evaluation above
target (exclusive) to the first observed evaluation at or below target
(inclusive). Report steps, tokens, estimated FLOPs and training seconds at
both ends. Do not interpolate. Flag attainment at initialization separately.
Keep non-attaining runs right-censored at the last evaluation, distinguish
failures from budget exhaustion and report attainment counts. Never assign a
missed target a fictitious crossing time or rank by successful runs alone.

Secondary thresholds are 3.0, 1.5, 1.2, 1.0 and 0.9 nats per token. Compare
paired replicates at equal budgets, plot individual traces and report means
and sample standard deviations for complete observations. Report final
scheduled validation loss and changes over shared progress intervals.
Treat comparisons across only three replicates as descriptive.

## Production design

- Stage 1 uses the [nine-cell grid](README.md#stage-1--independent-architectural-scaling)
  of depths 2, 4, 8 and widths 64, 128, 256. Run all with replicates 11, 22 and 33.
- Stage 2 adds D1 (1 × 256) and D2 (16 × 64) with the same replicates.
  Reuse the three production B2 runs (4 × 128). The parameter counts are
  832,256, 799,808 and 810,112 respectively.
- Randomize within each replicate using sweep seed 1002. Use the exact order
  in protocol.json. Keep initialization and sampling seeds separate. All
  architectures within each replicate receive the same ordered training windows.
- Use the [pinned TinyStories cache](manifest.json). Pack stories with EOS.
  Use 174 training characters plus EOS and unknown. Sample training starts
  uniformly with replacement. Score the same 512 validation starts from seed
  1001 at every evaluation. Each input contains 256 tokens with shifted targets.
  Score all 131,072 targets per evaluation in evaluation mode.
- Use the [decoder](../../src/transformer_playground/model.py) with 32 channels
  per attention head, causal attention, rotary base 10,000, pre-RMSNorm and
  final RMSNorm with epsilon 1e-5, 4× GELU MLP, tied embeddings, no projection
  biases and zero dropout. Initialize embedding and projection weights from
  a normal distribution with mean zero and standard deviation 0.02. Start
  normalization gains at one.

## Optimization and measurements

| Setting | Frozen value |
|---|---|
| Hardware and execution | RTX 5080 Laptop GPU, PyTorch 2.11.0+cu128, deterministic FP32 |
| Batch | 32 sequences in four microbatches of eight |
| Budget per run | 10,000 updates × 8,192 tokens = 81,920,000 tokens |
| AdamW | Betas 0.9 and 0.999, epsilon 1e-8, weight decay 0.01 on all parameters |
| Global gradient clipping | 1.0 after accumulation, record norm before clipping |
| Schedule | Linear warmup to 0.0003 at update 500, cosine decay to zero at update 10,000 |
| Validation | Step zero, every 100 updates and every preserved milestone, 107 observations |
| Preserved steps | 0, 1, 5, 10, 25, 50, 100, 250, 500, 1,000, 2,500, 5,000, 7,500, 10,000 |

Log every update. Training seconds include sampling, transfers and optimization.
Use synchronized training seconds for wall-clock comparisons. Report elapsed
time including validation and checkpointing separately. Use the [dense FLOP
estimate](PLAN.md#4-build-the-training-and-measurement-loop) consistently.
Do not stop early after attaining any threshold.

## Execution and recovery

Use the [sweep runner](../../SETUP.md#experiment-001-sweep-orchestration) after
approval. Run serially on an otherwise idle GPU. Keep the locked environment.
Stop on failure, preserve the original attempts, and investigate nonfinite
losses or gradients. Resume unchanged from the last published checkpoint
after resolving an interruption. If none exists, restart the same replicate
from initialization. Retain only one committed measurement per step for
analysis. Do not silently change hyperparameters, replace seeds or discard
failed runs. Document any deviations.

Verify every named checkpoint loads and matches its run and step before
declaring each stage complete. Expect 378 Stage 1 and 84 additional Stage 2
checkpoints. Across 33 runs, expect 330,000 updates, 2,703,360,000 tokens and
3,531 scheduled validation observations. [Estimated runtime](BENCHMARK.md)
is about 135 minutes excluding setup, interruptions and post-training work.

Final full-split scoring and quantitative analysis are separate from training.
Defer all [text generation work](GENERATION.md) until both stages finish and
all 462 checkpoints have been saved and verified.
