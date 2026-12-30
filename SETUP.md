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
