# Experiment 001 implementation plan

The primary question is which architecture reaches a given validation loss with the fewest training tokens. Also compare loss at equal compute and elapsed time. The [frozen protocol](PROTOCOL.md) sets the primary target at 2.0 nats per token and the budget at 10,000 updates. Report runs that never cross the target.

## Current roadmap

The learning pilot is complete. The current phase covers training, scheduled validation, metric logging and checkpoint saving.

| Milestone | Work |
| --- | --- |
| 009 | Complete · [Training protocol v1](PROTOCOL.md) frozen |
| 010 | Run Stage 1 after approval and verify saved checkpoints |
| 011 | Run Stage 2 after approval and verify the complete checkpoint inventory |

After training, perform the quantitative analysis and final full-split evaluation separately. Defer the entire text generation pipeline, including implementation and tests, until both stages have finished and all production checkpoints are saved and verified.

## First milestone

| Commit | Deliverable |
| --- | --- |
| 001 | Project environment and package structure |
| 002 | Character tokenizer and deterministic data pipeline |
| 003 | B2 transformer implementation and correctness tests |
| 004 | Training loop, metrics and checkpointing |
| 005 | First end-to-end B2 run from TinyStories text to a checkpoint and validation-loss plot |

Before expanding beyond B2, verify the tests pass, training loss falls on a tiny batch, validation loss is finite and checkpoint resume reproduces the data sequence and loss trajectory within documented numerical tolerance. Defer activation-space analysis and experimental architectures.

## 1. Build a local baseline

- [x] Create a project virtual environment and pyproject.toml. Use PyTorch, Hugging Face datasets, NumPy, Matplotlib and pytest. Lock the working environment and record the PyTorch build, device and precision.
- [x] Keep reusable data, model and training code in src/transformer_playground/. Keep configs, sweep generation and analysis in experiments/001_depth_width/. Ignore generated data, run logs and checkpoints in Git.
- [x] Make a CPU smoke test using a tiny local text fixture. It should run offline. Target the NVIDIA GeForce RTX 5080 Laptop GPU for training. Match the verified PyTorch 2.11.0+cu128 build in the project environment and check CUDA access there before the pilot.

## 2. Freeze the inputs

- [x] Pin the TinyStories dataset revision and use its train and validation splits. Map each distinct Unicode code point in the training split to one ID in sorted order. Preserve case, punctuation and whitespace. Reserve separate IDs for end-of-story and unknown characters. Save the mapping and reuse it across all runs. Map unseen validation characters to the unknown ID and report their frequency. Test round trips on training text.
- [x] Append an end-of-story token, pack continuous token streams and cache token IDs with split checksums and tokenizer metadata. Use 256 input tokens (one character per token except for special tokens) and one shifted target per position.
- [x] Use independent random number generators for model initialization, training windows, validation windows and sweep order. Derive initialization and training seeds separately from the replicate ID. Fix validation and sweep seeds across the study. For each replicate, give all architectures identical training windows in identical order. Test shifts and boundaries. Verify that changing model size or validation frequency leaves sampled training indices unchanged.

## 3. Implement and test one decoder

- [x] Start with B2, four layers and width 128. Use pre-RMSNorm, causal attention, rotary positions, 32 dimensions per head, a GELU MLP with 4x expansion, tied input/output weights, no biases and zero dropout. Initialize embedding and projection weights from a zero-mean normal distribution with standard deviation 0.02 across all architectures. Set RMSNorm gains to one, epsilon to 1e-5 and the rotary base to 10,000.
- [x] Check B2 against `P = Vd + 12Ld² + (2L + 1)d`. Count the tied embedding once, four standard multi-head attention projections and two bias-free MLP projections per block, plus two RMSNorm scales per block and one final RMSNorm scale. Check head counts, finite gradients and output shapes. Changing a future token must leave earlier logits unchanged. Overfit a tiny batch before training on TinyStories.

## 4. Build the training and measurement loop

- [x] Start with AdamW, peak learning rate 0.0003, 5% linear warmup and cosine decay. Configure the schedule horizon separately from the run stop step. Use 8,192 tokens per optimizer step. Use gradient accumulation with a provisional microbatch of eight sequences.
- [x] Score the same fixed validation windows for every run with dropout disabled. Log resolved config, code revision and local changes, all four seeds, dataset identity and hardware per run. Save model, optimizer, scheduler, sampler and RNG states. Test interrupted versus uninterrupted training.
- [x] Write JSONL metrics for step, tokens, training loss, pre-clipping gradient norm, learning rate, throughput, cumulative estimated FLOPs and elapsed seconds. Measure validation cross-entropy in nats per token at step zero, fixed intervals and the final step.
- [x] Synchronize accelerator timing at measurement boundaries. Record training time including data loading separately from total time including validation and checkpointing. Run timing comparisons on the same idle device.
- [x] Estimate training FLOPs per token as 6 × (12 L d² + V d) + 12 L T d for depth L, width d, vocabulary V and context T. This counts dense forward and backward matrix products including the output projection and full-square attention. Keep theoretical FLOPs separate from measured throughput and hardware utilization. Document omitted operations and causal kernel savings.

## 5. Complete the B2 baseline

Use replicate 11 for 10,000 updates with a matching schedule horizon, 500 warmup steps and 8,192 training tokens per update. Score 128 fixed validation windows every 100 steps and at all preserved checkpoints. Preserve steps 0, 1, 5, 10, 25, 50, 100, 250, 500, 1,000, 2,500, 5,000, 7,500 and 10,000. This gives 107 evaluations. Keep the baseline separate from production.

- [x] Run B2 on the target GPU. See [baseline results](BASELINE.md). Record the command, configuration, data identity, metrics and checkpoint location. Plot validation loss and verify the first milestone criteria before proceeding.

## 6. Pilot and freeze the protocol

- [x] Commit 006 implemented the [sweep runner](sweep.py) with separate pilot and production directories, ordered job manifests, checkpoint recovery and failure logs. See the [usage guide](../../SETUP.md#experiment-001-sweep-orchestration).
- [x] Retain global gradient clipping at 1.0 provisionally following the [B2 comparison](CLIPPING.md). Monitor clipping across pilot shapes. Use deterministic CUDA FP32 for the pilot after observing [replay drift](BASELINE.md) under default execution.
- [x] Compare deterministic and default CUDA performance using the same shapes, sampling, batch size and schedule. Include the two extra Stage 2 shapes in runtime estimates.

- [x] Benchmark all nine Stage 1 architectures on the same idle GPU. Use equal warmup and measured update counts, the same precision, execution mode, microbatch and token budget per update. Record median step time, aggregate training tokens per second and peak GPU memory for each shape. Exclude warmup, validation and checkpoint writes from measured training throughput. Measure evaluation and checkpoint overhead separately for elapsed runtime estimates.
- [x] Run A1, B2 and C3 for 100 updates each on one seed. Set warmup and cosine decay using a shared provisional production-length horizon. Stop at update 100 without compressing the schedule. Test that pilot learning rates match the first 100 updates of that longer schedule. Check memory, throughput, loss curves, timing and resume behavior. [Commit 008](PILOT.md) extended the pilot to 1,000 steps and identified 2.0 nats per token as a candidate target.
- [x] Benchmark validation overhead at 128, 256, 512 and 1,024 windows. [Commit 007 results](BENCHMARK.md) support 512 for the pilot and a common microbatch of eight.
- [x] Save the selected validation starts once with the split checksum and verify identical indices for every production run. Use only these fixed-window scores for learning curves and target crossings.
- [x] Freeze optimizer settings and precision. Freeze and record the final schedule including warmup length and decay horizon, common token budget, validation cadence and sample size, target loss, seeds, runtime estimate and failure handling before production. Keep pilot results separate. Restart production from scratch.

## 7. Run the comparisons

- [ ] Stage 1 uses the nine grid cells with seeds 11, 22 and 33 for 27 runs. Randomize execution order within seed. Give each run a unique config and seed identifier. Resume incomplete runs and skip completed ones.
- [ ] For Stage 2, compare 1 × 256 and 16 × 64 against B2 (4 × 128) as specified in the README. Verify actual counts within 5% of B2 before launching. Reuse the three Stage 1 B2 runs only under an identical protocol. This adds six runs.
- [ ] Verify the inventory against the frozen schedule for each architecture and replicate, including step zero. Check that every expected checkpoint loads and matches its run and step. Under the frozen schedule, expect 378 Stage 1 checkpoints and 84 additional Stage 2 checkpoints. Count reused B2 checkpoints once.

### Post-training quantitative analysis

- [ ] Evaluate each final model separately on the full validation stream in evaluation mode without gradients. Starting at index 0, use up to 256 input tokens and their one-token-shifted targets. Advance 256 positions and reset context between blocks. Keep EOS tokens and allow story boundaries within blocks. Score the final short block without padding. Sum token losses and divide by the number of scored targets. For the pinned split, 75,048 full blocks plus 19 final targets cover all 19,212,307 predictable tokens exactly once. Record this score and evaluation duration separately from training and scheduled validation.
- [ ] Compare paired seed results. Report all seed traces and mean with sample standard deviation. Plot loss against steps, tokens, FLOPs and seconds over shared ranges. Steps and tokens are proportional at fixed batch size.
- [ ] Treat target crossing as interval-censored. Report the preceding evaluation above target and the first observed evaluation at or below target as (previous, observed] in steps, tokens, estimated FLOPs and seconds. Flag runs already at target at step zero. Retain runs without an observed crossing as right-censored at their last evaluation. Report attainment counts alongside final loss and loss decrease per progress interval. Show how the effect of width changes with depth. Discuss shared optimizer settings and small sample size. Update both READMEs with results and links to plots.

## 8. Projected training workload

With B2 reused, 33 runs at 10,000 updates each give 330,000 updates and 2,703,360,000 training tokens. The frozen schedule yields 3,531 scheduled validation measurements and 462 preserved checkpoints.

The 33 final full-split evaluations and [offline text generation](GENERATION.md) are separate post-training tasks. Neither contributes to the training budget or timing.
