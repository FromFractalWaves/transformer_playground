"""Fixed-token decoder training. Each invocation writes a fresh run segment."""

import json
import math
import platform
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from .data import Seeds, Windows
from .model import Decoder


@dataclass(frozen=True)
class Config:
    horizon: int
    device: str = "cuda"
    replicate: int = 11
    n_layers: int = 4
    d_model: int = 128
    context: int = 256
    batch: int = 32
    microbatch: int = 8
    validation_windows: int = 128
    interval: int = 100
    milestones: tuple[int, ...] = (0, 1, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 7500, 10000)
    peak_lr: float = 0.0003
    weight_decay: float = 0.01
    clip: float | None = 1.0

    def __post_init__(self):
        if self.clip is not None and (not math.isfinite(self.clip) or self.clip <= 0):
            raise ValueError("Clipping threshold must be positive and finite or None")
        if self.horizon < 2 or min(self.batch, self.microbatch, self.interval,
                                    self.validation_windows, self.context) < 1:
            raise ValueError("Invalid schedule or batch dimensions")
        if self.batch % self.microbatch:
            raise ValueError("Microbatch must divide the training batch")
        if self.device not in ("cpu", "cuda"):
            raise ValueError("Expected cpu or cuda")


def learning_rate(config, step):
    """One-based update number. The stop step never changes this curve."""
    warmup = math.ceil(config.horizon * 0.05)
    if step <= warmup:
        return config.peak_lr * step / warmup
    progress = (step - warmup) / (config.horizon - warmup)
    return config.peak_lr * (1 + math.cos(math.pi * progress)) / 2


def estimated_flops_per_token(c, vocab):
    # Dense forward + backward, full-square attention. Excludes elementwise
    # operations and optimizer work, and ignores causal kernel savings.
    return 6 * (12 * c.n_layers * c.d_model**2 + vocab * c.d_model) + (
        12 * c.n_layers * c.context * c.d_model
    )


def loss_for(model, windows, starts, device):
    x, y = windows.batch(starts)
    logits = model(x.to(device))
    return F.cross_entropy(logits.flatten(0, 1), y.to(device).flatten())


@torch.no_grad()
def evaluate(model, windows, starts, c):
    model.eval()
    total = 0
    for i in range(0, len(starts), c.microbatch):
        chunk = starts[i:i + c.microbatch]
        total += loss_for(model, windows, chunk, c.device) * len(chunk)
    model.train()
    return total.item() / len(starts)


def update(model, optimizer, windows, starts, c, lr):
    optimizer.param_groups[0]["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    total = 0
    for i in range(0, c.batch, c.microbatch):
        chunk = starts[i:i + c.microbatch]
        loss = loss_for(model, windows, chunk, c.device) * (len(chunk) / c.batch)
        loss.backward()
        total += loss.detach()
    if c.clip is None:
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        norm = torch.nn.utils.get_total_norm(gradients, error_if_nonfinite=True)
    else:
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), c.clip, error_if_nonfinite=True)
    optimizer.step()
    return total.item(), norm.item()


def provenance(device):
    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    return dict(revision=git("rev-parse", "HEAD"), changes=git("status", "--porcelain"),
                diff=git("diff", "HEAD"), torch=str(torch.__version__),
                deterministic=torch.are_deterministic_algorithms_enabled(),
                hardware=torch.cuda.get_device_name() if device == "cuda" else platform.machine(),
                cuda=torch.version.cuda, precision="float32", python=platform.python_version())


def train(c: Config, streams, manifest, output: Path, stop: int, resume: Path | None = None):
    """Resume from a completed checkpoint into a new directory, preserving raw logs."""
    if not 1 <= stop <= c.horizon:
        raise ValueError("Stop must be within the schedule horizon")
    if c.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    seeds = Seeds.for_replicate(c.replicate)
    torch.manual_seed(seeds.initialization)
    vocab = manifest["vocab_size"]
    model = Decoder(vocab, n_layers=c.n_layers, d_model=c.d_model, context=c.context).to(c.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=c.peak_lr, weight_decay=c.weight_decay)
    training = Windows(streams["train"], seeds.training, c.context)
    validation = Windows(streams["validation"], seeds.validation, c.context)
    fixed = validation.sample_starts(c.validation_windows)
    identity = dict(config=asdict(c), seeds=asdict(seeds), dataset=manifest)
    first = 0
    train_seconds = elapsed = 0.0
    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise ValueError("Checkpoint configuration or dataset mismatch")
        first = state["step"]  # Complete scheduler state for the fixed LR function.
        if first >= stop:
            raise ValueError("Resume must advance beyond the checkpoint")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        training.rng.bit_generator.state = state["sampler"]
        torch.set_rng_state(state["cpu_rng"])
        if c.device == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        train_seconds = state["train_seconds"]
        elapsed = state["elapsed_seconds"]
        # The checkpoint itself cannot include its own write duration.
        # Recover that time from the completed row when the log is available.
        log_path = resume.parent / "metrics.jsonl"
        if log_path.exists():
            with log_path.open() as previous:
                for line in previous:
                    if not line.endswith("\n"):
                        break
                    record = json.loads(line)
                    if record["step"] == first:
                        elapsed = record["elapsed_seconds"]
                        break
        del state

    output.mkdir(parents=True, exist_ok=False)
    metadata = dict(**identity, stop=stop, resume=str(resume.resolve()) if resume else None,
                    environment=provenance(c.device), validation_starts=fixed.tolist(),
                    parameters=sum(p.numel() for p in model.parameters()))
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")

    def clock():
        if c.device == "cuda":
            torch.cuda.synchronize()
        return perf_counter()

    origin = clock()
    with (output / "metrics.jsonl").open("x") as log:
        for step in range(first + 1 if resume else 0, stop + 1):
            row = {"step": step}
            if step:
                start = clock()
                starts = training.sample_starts(c.batch)
                lr = learning_rate(c, step)
                loss, norm = update(model, optimizer, training, starts, c, lr)
                duration = clock() - start
                train_seconds += duration
                row.update(train_loss=loss, grad_norm=norm, lr=lr,
                           tokens_per_second=c.batch * c.context / duration)
            tokens = step * c.batch * c.context
            row.update(tokens=tokens, estimated_flops=tokens * estimated_flops_per_token(c, vocab),
                       train_seconds=train_seconds)
            evaluate_now = step % c.interval == 0 or step == stop or step in c.milestones
            if evaluate_now:
                row["validation_loss"] = evaluate(model, validation, fixed, c)
                checkpoint = dict(identity=identity, step=step, model=model.state_dict(),
                                  optimizer=optimizer.state_dict(), sampler=training.rng.bit_generator.state,
                                  cpu_rng=torch.get_rng_state(), train_seconds=train_seconds,
                                  elapsed_seconds=elapsed + clock() - origin)
                if c.device == "cuda":
                    checkpoint["cuda_rng"] = torch.cuda.get_rng_state()
                temporary = output / "latest.tmp"
                torch.save(checkpoint, temporary)
            if c.device == "cuda":
                row["segment_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            row["elapsed_seconds"] = elapsed + clock() - origin
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            # Only publish a resume point once its metric row is complete.
            if evaluate_now:
                if step in c.milestones:
                    (output / f"step-{step:05d}.pt").hardlink_to(temporary)
                temporary.replace(output / "latest.pt")
