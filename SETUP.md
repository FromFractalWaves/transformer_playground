# Local setup

The lockfile targets Linux x86-64, Python 3.13 and PyTorch 2.11.0 with CUDA 12.8.
From the repository root, install the locked packages and run the offline checks.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install uv==0.14.0
.venv/bin/uv sync --locked --inexact
.venv/bin/python -m pytest -q -rs
```

The inexact sync keeps pip and uv in the environment. Use a fresh virtual
environment to avoid unrelated packages. The project installs in editable mode.

The smoke test runs a float32 matrix multiplication and checks its gradient on
CPU and CUDA. A skipped CUDA test means GPU execution remains unverified.
Before training, check the device and build from the same environment.

```bash
.venv/bin/python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())'
```

The target is an NVIDIA GeForce RTX 5080 Laptop GPU. Training precision will
be selected during the pilot. Keep local datasets, logs and model states in
`data/`, `runs/` and `checkpoints/` respectively. These directories are ignored by Git.

## Experiment 001 data

Run once from the repository root. Allow roughly 7 GiB for the Hugging Face
cache and packed tokens combined.

```bash
HF_HOME="$PWD/data/hf" .venv/bin/python experiments/001_depth_width/prepare.py
```

The script checks both streams against the committed manifest before publishing
`data/tinystories/`. It refuses to overwrite an existing output directory.
IDs 0 and 1 represent end-of-story and unknown. The remaining IDs follow the
manifest's character order, starting at 2. Each story contributes one extra
end-of-story token. Unknown rates exclude those extra tokens from the denominator.

Use `Seeds.for_replicate` to obtain separate initialization and training seeds.
Validation and sweep order default to fixed seeds 1001 and 1002.
Sample training starts uniformly with replacement. For validation, sample
starts once and reuse them at every evaluation. Each row reads 257 consecutive
tokens, including any story boundaries. The first 256 are inputs and the last
256 are next-character targets.

## B2 training

From the repository root, see the available options with
`.venv/bin/python experiments/001_depth_width/train.py --help`.
The following commands illustrate a short run and continuation. The horizon
is an example, and the production budget remains open.

```bash
.venv/bin/python experiments/001_depth_width/train.py runs/b2-a --horizon 1000 --stop 10
.venv/bin/python experiments/001_depth_width/train.py runs/b2-b --horizon 1000 --stop 20 --resume runs/b2-a/latest.pt
```

The stop step is absolute. Keep all other settings unchanged on resume.
Each segment requires a new directory. It records configuration and fixed
validation indices in `run.json`, per-update metrics in `metrics.jsonl`, and
atomically replaces `latest.pt` after each evaluation. Named milestone
checkpoints are hard links that survive replacement of the latest file. Treat
all checkpoints as read-only and use a filesystem supporting hard links. For recovery
after a crash, use parent metrics only through the checkpoint step. Retain
later records separately. Keep the parent log beside its checkpoint to include
the checkpoint write duration in resumed elapsed time.

Provisional defaults are float32, AdamW (betas 0.9 and 0.999, epsilon 1e-8,
weight decay 0.01 on all parameters), global gradient clipping at 1.0 and
four microbatches of eight sequences. The learning rate peaks at 0.0003 after
5% of the horizon rounded up, then follows a cosine to zero. Validation uses
128 fixed windows every 100 updates, at each milestone and at the segment end.
The milestones are 0, 1, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000,
7500 and 10000. Checkpoints created before the introduction of milestones
have a different configuration and cannot be resumed by this version.
Loss is mean cross-entropy in nats per token. Training time includes sampling,
transfers and updates. Elapsed time also includes evaluation and checkpoint
writes, excluding setup and downtime between segments. FLOPs are theoretical
dense estimates as described in the experiment plan.

## Experiment 001 sweep orchestration

Preview the run order and verify model parameter counts without loading data,
allocating GPU weights or creating output directories.

```bash
.venv/bin/python experiments/001_depth_width/sweep.py pilot
.venv/bin/python experiments/001_depth_width/sweep.py stage1
.venv/bin/python experiments/001_depth_width/sweep.py stage2
```

Training requires adding `--execute`. Obtain approval before full sweeps.
The pilot uses A1, B2 and C3 with replicate 11 and stops after 100 updates.
The [frozen production protocol](experiments/001_depth_width/PROTOCOL.md) uses deterministic CUDA FP32, a 10,000-step
horizon, clipping at 1.0, microbatches of eight and 512 validation windows.
Training overrides are available for pilots. Production previews and launches reject changes to the frozen settings. Stage 1 has 27 jobs. Stage 2 adds D1 (1 × 256)
and D2 (16 × 64) for each replicate and checks the Stage 1 B2 results before
execution. The pilot and earlier baseline cannot substitute for production B2.

The sweep only trains, validates, records metrics and saves checkpoints.
Keep all attempt directories across both stages, including earlier attempts
that hold milestone weights from before a restart. The [text generation plan](experiments/001_depth_width/GENERATION.md)
is deferred until all production checkpoints have been saved and verified.

Each stage gets its own directory under `runs/001_depth_width/` or `--root`.
An exclusive lock prevents concurrent writers in the same stage. The stage
plan records the ordered jobs, dataset, validation indices and stop step.
The runner stops at the first failure. Reissue the same command to skip
completed jobs and resume from the last published checkpoint. A job without
a checkpoint starts over. Use a new root for a pilot with different settings.

Each job retains raw attempts, a status file and any recorded failures.
The job-level `metrics.jsonl` combines completed portions of attempts without
duplicating steps. Use the individual attempt directories for checkpoints.
Recovery assumes the same code and runtime. The plan checks settings and
data identity but does not enforce identical software or hardware versions.
