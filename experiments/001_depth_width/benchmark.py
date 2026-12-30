"""Short CUDA benchmarks. Run each pass in a fresh process from the repo root."""

import argparse
import json
import os
import random
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from sweep import SHAPES, parameter_count
from transformer_playground.data import Seeds, Windows, load_cache
from transformer_playground.model import Decoder
from transformer_playground.training import Config, evaluate, learning_rate, provenance, update

WARMUP = 10
MEASURED = 30
SIZES = (128, 256, 512, 1024)


def clock():
    torch.cuda.synchronize()
    return perf_counter()


def measure(name, config, streams, manifest, reverse, scratch):
    c = config
    vocab = manifest["vocab_size"]
    expected = parameter_count(c, vocab)
    seeds = Seeds.for_replicate(c.replicate)
    training = Windows(streams["train"], seeds.training, c.context)
    validation = Windows(streams["validation"], seeds.validation, c.context)
    fixed = validation.sample_starts(max(SIZES))
    torch.cuda.empty_cache()
    torch.manual_seed(seeds.initialization)
    model = Decoder(vocab, n_layers=c.n_layers, d_model=c.d_model, context=c.context).cuda()
    assert sum(p.numel() for p in model.parameters()) == expected
    optimizer = torch.optim.AdamW(model.parameters(), lr=c.peak_lr, weight_decay=c.weight_decay)
    durations = []
    for step in range(1, WARMUP + MEASURED + 1):
        if step == WARMUP + 1:
            torch.cuda.reset_peak_memory_stats()
        start = clock()
        starts = training.sample_starts(c.batch)
        loss, norm = update(model, optimizer, training, starts, c, learning_rate(c, step))
        elapsed = clock() - start
        if step > WARMUP:
            durations.append(elapsed)
    result = dict(shape=name, config=asdict(c), parameters=expected, seconds=durations,
                  peak_bytes=torch.cuda.max_memory_allocated(),
                  reserved_bytes=torch.cuda.max_memory_reserved(), loss=loss, grad_norm=norm)
    if not torch.are_deterministic_algorithms_enabled():
        return result

    evaluate(model, validation, fixed[:128], c)
    timings = {}
    for size in reversed(SIZES) if reverse else SIZES:
        start = clock()
        score = evaluate(model, validation, fixed[:size], c)
        timings[size] = dict(seconds=clock() - start, loss=score)
    result["validation"] = timings
    result["checkpoint_seconds"] = []
    for _ in range(3):
        start = clock()
        state = dict(identity=dict(config=asdict(c), seeds=asdict(seeds), dataset=manifest),
                     step=step, model=model.state_dict(), optimizer=optimizer.state_dict(),
                     sampler=training.rng.bit_generator.state, cpu_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state(), train_seconds=sum(durations),
                     elapsed_seconds=sum(durations))
        torch.save(state, scratch / "latest.tmp")
        (scratch / "latest.tmp").replace(scratch / "latest.pt")
        result["checkpoint_seconds"].append(clock() - start)
    result["checkpoint_bytes"] = (scratch / "latest.pt").stat().st_size
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("mode", choices=("default", "deterministic"))
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if args.mode == "deterministic":
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
    else:
        os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
    manifest = json.loads(Path(__file__).with_name("manifest.json").read_text())
    data = Path("data/tinystories")
    if json.loads((data / "manifest.json").read_text()) != manifest:
        raise ValueError("Unexpected dataset")
    _, streams = load_cache(data)
    order = list(SHAPES)
    random.Random(1002).shuffle(order)
    if args.reverse:
        order.reverse()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as log, TemporaryDirectory(dir=args.output.parent) as tmp:
        header = dict(mode=args.mode, reverse=args.reverse, warmup=WARMUP, measured=MEASURED,
                      environment=provenance("cuda"), dataset=manifest["revision"],
                      device_bytes=torch.cuda.get_device_properties(0).total_memory)
        print(json.dumps(header), file=log, flush=True)
        for name in order:
            layers, width = SHAPES[name]
            config = Config(horizon=10000, n_layers=layers, d_model=width, validation_windows=512)
            row = measure(name, config, streams, manifest, args.reverse, Path(tmp))
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            print(name, round(MEASURED * config.batch * config.context / sum(row["seconds"])),
                  "tokens/s", flush=True)


if __name__ == "__main__":
    main()
