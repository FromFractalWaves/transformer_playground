"""Read-only production verification. Run from repo root after all jobs exit."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from runpy import run_path

import torch

from transformer_playground.data import Windows, load_cache
from transformer_playground.model import Decoder
from transformer_playground.training import estimated_flops_per_token, learning_rate

RUNS = Path("runs/001_depth_width")
EXPERIMENT = Path("experiments/001_depth_width")
REVISIONS = {
    "stage1": "f44d39a5c4864c0c6372991e095382a6987a92cc",
    "stage2": "360ed4b01127ab15726dbf52a19cc01a4ce75a9a",
}


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_checkpoint(path, step, identity, model, sampler, row):
    state = torch.load(path, weights_only=True, map_location="cpu")
    require(state["step"] == step and state["identity"] == identity, f"identity {path}")
    require(state["sampler"] == sampler.rng.bit_generator.state, f"sampler {path}")
    require(state["train_seconds"] == row["train_seconds"], f"timing {path}")
    for key in ("cpu_rng", "cuda_rng"):
        rng = state[key]
        require(rng.dtype == torch.uint8 and rng.numel() > 0, f"{key} {path}")
    torch.Generator().set_state(state["cpu_rng"])
    if step == 0:
        for key, initial in model.state_dict().items():
            require(torch.equal(initial, state["model"][key]), f"initialization {key} {path}")
    model.load_state_dict(state["model"], strict=True)
    params = list(model.parameters())
    optimizer = state["optimizer"]
    group, = optimizer["param_groups"]
    require(len(group["params"]) == len(params), f"optimizer parameters {path}")
    require(group["betas"] == (0.9, 0.999) and group["eps"] == 1e-8
            and group["weight_decay"] == 0.01 and group["lr"] == row.get("lr", 0.0003),
            f"optimizer config {path}")
    require(len(optimizer["state"]) == (len(params) if step else 0), f"Adam states {path}")
    for index, param in zip(group["params"], params, strict=True):
        require(torch.isfinite(param).all(), f"weights {path}")
        if step:
            moments = optimizer["state"][index]
            require(moments["step"].item() == step, f"optimizer step {path}")
            for key in ("exp_avg", "exp_avg_sq"):
                t = moments[key]
                require(t.shape == param.shape and torch.isfinite(t).all(), f"{key} {path}")


def verify_job(folder, c, manifest, starts, seeds, train_size):
    status = read(folder / "status.json")
    require(status["state"] == "complete" and status["step"] == 10000, f"status {folder}")
    rows = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
    require(len(rows) == 10001, f"row count {folder}")
    expected = set(range(0, 10001, 100)) | set(c.milestones)
    require(len(expected) == 107, "unexpected validation schedule")
    flops = estimated_flops_per_token(c, manifest["vocab_size"])
    previous_train, previous_elapsed = -1, -1
    for step, row in enumerate(rows):
        require(row["step"] == step and row["tokens"] == 8192 * step
                and row["estimated_flops"] == flops * 8192 * step, f"budget {folder} {step}")
        require(all(math.isfinite(x) for x in row.values()), f"nonfinite {folder} {step}")
        require(("validation_loss" in row) == (step in expected), f"evaluation {folder} {step}")
        require(previous_train < row["train_seconds"] <= row["elapsed_seconds"]
                and previous_elapsed < row["elapsed_seconds"], f"time {folder} {step}")
        previous_train, previous_elapsed = row["train_seconds"], row["elapsed_seconds"]
        if step:
            require(row["lr"] == learning_rate(c, step) and row["grad_norm"] >= 0
                    and row["train_loss"] >= 0 and row["tokens_per_second"] > 0,
                    f"update {folder} {step}")
    require(rows[-1]["validation_loss"] == status["validation_loss"], f"final status {folder}")

    torch.manual_seed(seeds["initialization"])
    model = Decoder(manifest["vocab_size"], n_layers=c.n_layers, d_model=c.d_model, context=c.context)
    sampler = Windows(range(train_size), seeds["training"], c.context)
    identity = dict(config=vars(c), seeds=seeds, dataset=manifest)
    count = 0
    previous = -1
    sampled = 0
    attempts = sorted(folder.glob("attempt-*"))
    for attempt in attempts:
        latest = attempt / "latest.pt"
        if not latest.exists():
            continue
        meta = read(attempt / "run.json")
        for key, value in identity.items():
            require(meta[key] == json.loads(json.dumps(value)), f"{key} {attempt}")
        require(meta["parameters"] == sum(p.numel() for p in model.parameters())
                and meta["validation_starts"] == starts and meta["stop"] == 10000, f"metadata {attempt}")
        env = meta["environment"]
        require(env["revision"] == REVISIONS[folder.parent.name] and env["deterministic"] and not env["diff"]
                and env["torch"] == "2.11.0+cu128" and env["precision"] == "float32"
                and "5080" in env["hardware"], f"environment {attempt}")
        end = torch.load(latest, map_location="cpu", weights_only=True)["step"]
        require(previous < end <= 10000, f"segment {attempt}")
        with (attempt / "metrics.jsonl").open() as raw:
            for step in range(previous+1, end+1):
                require(json.loads(next(raw)) == rows[step], f"raw metric {attempt} {step}")
        for step in c.milestones:
            if previous < step <= end:
                sampler.sample_starts((step-sampled)*c.batch)
                sampled = step
                path = attempt / f"step-{step:05d}.pt"
                check_checkpoint(path, step, identity, model, sampler, rows[step])
                count += 1
        previous = end
    require(previous == 10000 and count == 14 and (folder/status["checkpoint"]).samefile(
        latest.parent / "step-10000.pt"), f"final checkpoint {folder}")
    return dict(job=folder.name, attempts=len(attempts), checkpoints=count, updates=len(rows)-1,
                evaluations=len(expected), tokens=rows[-1]["tokens"])


def main(default_stage=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if default_stage is None:
        parser.add_argument("stage", choices=tuple(REVISIONS))
    parser.add_argument("--write-checksums", type=Path, help="Create a new manifest at an unused path")
    args = parser.parse_args()
    stage = default_stage or args.stage
    root = RUNS / stage
    torch.set_num_threads(1)
    protocol = read(EXPERIMENT / "protocol.json")
    manifest = read(EXPERIMENT / "manifest.json")
    require(read(Path("data/tinystories/manifest.json")) == manifest, "cache manifest")
    _, streams = load_cache(Path("data/tinystories"))
    experiment = run_path(str(EXPERIMENT / "sweep.py"))
    jobs = experiment["build_jobs"](stage, horizon=10000, validation_windows=512)
    starts = experiment["check_protocol"](stage, jobs, 10000)
    if stage == "stage2":
        experiment["check_stage1"](RUNS / "stage1", jobs, manifest, 10000, starts)
    plan = read(root / "plan.json")
    require(plan["dataset"] == manifest and plan["deterministic"] and plan["stop"] == 10000
            and plan["validation_starts"] == starts, "frozen plan")
    require(plan["jobs"] == json.loads(json.dumps([(k, vars(c)) for k, c in jobs.items()])), "order")
    require(len(jobs) == {"stage1": 27, "stage2": 6}[stage] and {p.name for p in root.iterdir() if p.is_dir()} == set(jobs),
            "job list")
    results = []
    for name, config in jobs.items():
        result = verify_job(root/name, config, manifest, starts, protocol["seeds"][str(config.replicate)],
                            len(streams["train"]))
        print(json.dumps(result), flush=True)
        results.append(result)
    if args.write_checksums:
        write_checksums(root, args.write_checksums)
    print(json.dumps({k: sum(r[k] for r in results) for k in results[0] if k != "job"}))


def write_checksums(root, output):
    with output.open("x") as sums:
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.name != ".lock":
                with path.open("rb") as f:
                    digest = hashlib.file_digest(f, "sha256").hexdigest()
                print(digest, path, sep="  ", file=sums)



if __name__ == "__main__":
    main()
