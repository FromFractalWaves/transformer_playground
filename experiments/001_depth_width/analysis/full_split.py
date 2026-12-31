"""Independent final held-out scoring, never used to calculate crossings."""

import argparse
import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from analyze import DATA, EXP, P, digest, jobs, verified
from transformer_playground.model import Decoder


def blocks(tokens, context, batch):
    """Disjoint targets. The final token of each block starts the next input."""
    n = len(tokens) - 1
    complete = n // context * context
    for start in range(0, complete, batch * context):
        stop = min(start + batch * context, complete)
        yield tokens[start:stop].view(-1, context), tokens[start+1:stop+1].view(-1, context)
    if complete < n:
        yield tokens[None, complete:n], tokens[None, complete+1:]


@torch.inference_mode()
def score(model, tokens, context, batch):
    model.eval()
    total = torch.zeros((), device=tokens.device, dtype=torch.float64)
    count = 0
    for inputs, targets in blocks(tokens, context, batch):
        logits = model(inputs)
        losses = cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="none")
        total += losses.sum(dtype=torch.float64)
        count += targets.numel()
    if count != len(tokens) - 1 or not math.isfinite(total.item()):
        raise ValueError("Invalid coverage or loss")
    return total.item() / count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA / "full_split.jsonl")
    parser.add_argument("--resume", action="store_true", help="Validate and retain completed records")
    args = parser.parse_args()
    output = args.output
    output.parent.mkdir(exist_ok=True, parents=True)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    path = EXP.parents[1] / "data/tinystories/validation.bin"
    if digest(path) != P["validation_sha256"]:
        raise ValueError("Validation checksum mismatch")
    tokens = torch.from_numpy(np.fromfile(path, dtype="<u2").astype(np.int64)).cuda()
    batch = 128
    done = {}
    if args.resume:
        with output.open() as source:
            for line in source:
                r = json.loads(line)
                key = r["model"], r["seed"]
                if (key in done or r["targets"] != len(tokens)-1 or r["batch"] != batch
                        or r["context"] != 256 or not math.isfinite(r["full_loss"])
                        or r["device"] != torch.cuda.get_device_name()
                        or r["torch"] != str(torch.__version__) or not line.endswith("\n")):
                    raise ValueError(f"Invalid previous score {key}")
                done[key] = r["sha256"]
        expected = {(m,s) for m,s,_,_ in jobs()}
        if not done.keys() <= expected:
            raise ValueError("Unknown previous score")
    with output.open("a" if args.resume else "x") as out:
        for name, seed, folder, sums in jobs():
            status = json.loads(verified(folder / "status.json", sums).read_text())
            checkpoint = verified(folder / status["checkpoint"], sums)
            if (name, seed) in done:
                if done[name, seed] != sums[checkpoint]:
                    raise ValueError(f"Previous score mismatches {checkpoint}")
                continue
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            layers, width = P["shapes"][name]
            cfg = state["identity"]["config"]
            if (state["step"], cfg["replicate"], cfg["n_layers"], cfg["d_model"]) != (
                    10000, seed, layers, width):
                raise ValueError(checkpoint)
            model = Decoder(176, n_layers=layers, d_model=width)
            model.load_state_dict(state["model"])
            model.cuda()
            torch.cuda.synchronize()
            start = perf_counter()
            loss = score(model, tokens, 256, batch)
            torch.cuda.synchronize()
            seconds = perf_counter() - start
            result = dict(model=name, seed=seed, full_loss=loss, seconds=seconds,
                          targets=len(tokens)-1, context=256, batch=batch, sha256=sums[checkpoint],
                          torch=str(torch.__version__), device=torch.cuda.get_device_name())
            print(json.dumps(result, allow_nan=False), file=out, flush=True)
            print(name, seed, round(seconds, 2), "s", flush=True)
            del model, state


if __name__ == "__main__":
    main()
