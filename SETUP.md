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
