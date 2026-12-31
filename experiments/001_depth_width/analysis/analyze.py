"""Experiment 001. Read audited production logs only. All outputs live here."""

import argparse
import csv
import hashlib
import json
import math
from itertools import combinations
from pathlib import Path
from statistics import mean, median, stdev

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
RUNS = EXP.parents[1] / "runs/001_depth_width"
P = json.loads((EXP / "protocol.json").read_text())
MODELS = list(P["shapes"])
SEEDS = [int(k) for k in P["seeds"]]
AXES = ("step", "tokens", "estimated_flops", "train_seconds")
TARGETS = [P["primary_loss"], *P["secondary_losses"]]
DATA = HERE / "data"


def save(name, rows):
    DATA.mkdir(exist_ok=True)
    with (DATA / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def jobs():
    for stage, names in P["order"].items():
        sums = {}
        for line in (EXP / stage / "SHA256SUMS").read_text().splitlines():
            checksum, path = line.split("  ", 1)
            sums[EXP.parents[1] / path] = checksum
        for name in names:
            folder = RUNS / stage / name
            model, seed = name.split("-seed")
            yield model, int(seed), folder, sums


def verified(path, sums):
    if digest(path) != sums[path]:
        raise ValueError(f"Checksum mismatch at {path}")
    return path


def load():
    runs = {}
    schedule = sorted(set(range(0, 10001, 100)) | set(P["config"]["milestones"]))
    for model, seed, folder, sums in jobs():
        status = json.loads(verified(folder / "status.json", sums).read_text())
        if status["state"] != "complete":
            raise ValueError(f"Unexpected failure at {folder}. Preserve and review before analysis.")
        with verified(folder / "metrics.jsonl", sums).open() as f:
            raw = [json.loads(line) for line in f]
        rows = [r for r in raw if "validation_loss" in r]
        if ([r["step"] for r in raw] != list(range(10001))
                or [r["step"] for r in rows] != schedule
                or any(not math.isfinite(r["validation_loss"]) for r in rows)
                or (model, seed) in runs):
            raise ValueError(f"Unexpected series at {folder}")
        runs[model, seed] = rows
    if set(runs) != {(m, s) for m in MODELS for s in SEEDS}:
        raise ValueError("Unmatched production runs")
    return runs


def crossing(rows, target, exhausted=True):
    """An absent upper endpoint denotes censoring. Never fill in a crossing."""
    for i, row in enumerate(rows):
        if row["validation_loss"] <= target:
            return ("interval", rows[i-1], row) if i else ("initial", None, row)
    return ("budget" if exhausted else "failure"), rows[-1], None


def bounds(rows, target):
    status, left, right = crossing(rows, target)
    out = dict(status=status)
    for key in (*AXES, "validation_loss"):
        out[key + "_lo"] = left[key] if left else None
        out[key + "_hi"] = right[key] if right else None
    return out


def describe(values):
    return mean(values), stdev(values)


def targets(runs, levels):
    details, summaries = [], []
    for t in levels:
        for m in MODELS:
            group = [dict(target=t, model=m, seed=s, **bounds(runs[m, s], t)) for s in SEEDS]
            details.extend(group)
            hit = sum(r["step_hi"] is not None for r in group)
            record = dict(target=t, model=m, attained=hit, total=len(group))
            for axis in AXES:
                for side in ("lo", "hi"):
                    key = axis + "_" + side
                    values = [r[key] for r in group]
                    # Only summarize complete endpoints. A censor time is not a crossing.
                    stats = describe(values) if hit == len(group) and None not in values else (None, None)
                    record[key + "_mean"], record[key + "_sd"] = stats
            summaries.append(record)
    return details, summaries


def grouped(rows, keys, metrics):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    output = []
    for group, entries in groups.items():
        if sorted(r["seed"] for r in entries) != SEEDS:
            raise ValueError("Missing or duplicated seed")
        result = dict(zip(keys, group))
        for field in metrics:
            values = [r[field] for r in entries]
            result[field + "_mean"], result[field + "_sd"] = describe(values)
        output.append(result)
    return output


def paired_targets(details):
    table = {(r["target"], r["model"], r["seed"]): r for r in details}
    pairs, summary = [], []
    for target in TARGETS:
        for a, b in combinations(MODELS, 2):
            for axis in AXES:
                group = []
                for seed in SEEDS:
                    x, y = (table[target, model, seed] for model in (a, b))
                    lo, hi = axis + "_lo", axis + "_hi"
                    # If A and B are in (l,u], their difference is in (lA-uB,uA-lB).
                    low = x[lo] - y[hi] if None not in (x[lo], y[hi]) else None
                    high = x[hi] - y[lo] if None not in (x[hi], y[lo]) else None
                    observed = x[hi] - y[hi] if None not in (x[hi], y[hi]) else None
                    outcome = "overlap" if observed is not None else "unresolved"
                    if high is not None and high <= 0:
                        outcome = "a_earlier"
                    elif low is not None and low >= 0:
                        outcome = "b_earlier"
                    group.append(dict(target=target, a=a, b=b, axis=axis, seed=seed,
                                      a_status=x["status"], b_status=y["status"],
                                      lower=low, upper=high, first_observed_delta=observed,
                                      order=outcome))
                pairs.extend(group)
                rec = dict(target=target, a=a, b=b, axis=axis)
                for outcome in ("a_earlier", "b_earlier", "overlap", "unresolved"):
                    rec[outcome] = sum(r["order"] == outcome for r in group)
                for key in ("lower", "upper", "first_observed_delta"):
                    values = [r[key] for r in group]
                    stats = describe(values) if None not in values else (None, None)
                    rec[key+"_mean"], rec[key+"_sd"] = stats
                summary.append(rec)
    save("paired_targets.csv", pairs)
    save("paired_target_summary.csv", summary)


def schedules(runs):
    traces, changes = [], []
    for m in MODELS:
        for s in SEEDS:
            series = runs[m, s]
            for row in series:
                traces.append(dict(model=m, seed=s, **{k: row[k] for k in
                                   (*AXES, "validation_loss", "elapsed_seconds")}))
            for left, right in zip(series, series[1:]):
                drop = left["validation_loss"] - right["validation_loss"]
                rec = dict(model=m, seed=s, start=left["step"], end=right["step"], drop=drop)
                for k in AXES:
                    rec["per_"+k] = drop / (right[k] - left[k])
                changes.append(rec)
    save("validation.csv", traces)
    save("curve_summary.csv", grouped(traces, ["model", "step"],
                                      [*AXES[1:], "validation_loss", "elapsed_seconds"]))
    save("changes.csv", changes)
    save("change_summary.csv", grouped(changes, ["model", "start", "end"],
                                      ["drop"] + ["per_"+k for k in AXES]))


def budgets(runs):
    # Operational rule for unequal grids. Never synthesize an evaluation.
    observations, contrasts = [], []
    for axis in ("tokens", "estimated_flops", "train_seconds"):
        support = min(series[-1][axis] for series in runs.values())
        for fraction in (.1, .5, 1.):
            cap = support * fraction
            matched = {}
            for (m, s), series in runs.items():
                row = max((r for r in series if r[axis] <= cap), key=lambda r: r[axis])
                matched[m, s] = row["validation_loss"]
                observations.append(dict(axis=axis, share=fraction, cap=cap, model=m, seed=s,
                                         step=row["step"], used=row[axis], slack=cap-row[axis],
                                         loss=row["validation_loss"]))
            for a, b in combinations(MODELS, 2):
                for s in SEEDS:
                    contrasts.append(dict(axis=axis, share=fraction, cap=cap, a=a, b=b, seed=s,
                                          delta=matched[a,s]-matched[b,s]))
    save("budget.csv", observations)
    save("budget_summary.csv", grouped(observations, ["axis","share","cap","model"],
                                       ["loss", "used", "slack"]))
    save("paired_budget.csv", contrasts)
    save("paired_budget_summary.csv", grouped(contrasts, ["axis","share","cap","a","b"], ["delta"]))


def endpoints(runs):
    scores = {}
    paths = {(m,s): (folder, sums) for m,s,folder,sums in jobs()}
    for line in (DATA / "full_split.jsonl").read_text().splitlines():
        info = json.loads(line)
        key = info["model"], info["seed"]
        folder, sums = paths[key]
        checkpoint = folder / json.loads((folder / "status.json").read_text())["checkpoint"]
        if (key in scores or info["targets"] != 19212307 or info["sha256"] != sums[checkpoint]
                or info["context"] != 256 or not math.isfinite(info["full_loss"])):
            raise ValueError(f"Invalid full evaluation for {key}")
        scores[key] = info
    if scores.keys() != runs.keys():
        raise ValueError("Expected 33 full scores")
    final = []
    for (m,s), series in runs.items():
        r = series[-1]
        info = scores[m,s]
        folder, _ = paths[m,s]
        with (folder / "metrics.jsonl").open() as f:
            norms = [row["grad_norm"] for row in map(json.loads, f) if row["step"]]
        final.append(dict(model=m, seed=s, scheduled=r["validation_loss"], full=info["full_loss"],
                          full_seconds=info["seconds"], seconds=r["train_seconds"],
                          elapsed=r["elapsed_seconds"], tokens_s=r["tokens"]/r["train_seconds"],
                          estimated_flops=r["estimated_flops"], median_norm=median(norms),
                          clipped_fraction=mean(n > P["config"]["clip"] for n in norms)))
    save("final.csv", final)
    save("final_summary.csv", grouped(final, ["model"], list(final[0])[2:]))
    pairs = []
    for a,b in combinations(MODELS, 2):
        for s in SEEDS:
            pairs.append(dict(a=a, b=b, seed=s,
                              scheduled=runs[a,s][-1]["validation_loss"]-runs[b,s][-1]["validation_loss"],
                              full=scores[a,s]["full_loss"]-scores[b,s]["full_loss"]))
    save("paired_final.csv", pairs)
    save("paired_final_summary.csv", grouped(pairs, ["a","b"], ["scheduled","full"]))


def phases(runs):
    # Summaries use only observed endpoints. Adjacent observations are in changes.csv.
    cuts = [0, 100, 500, 1000, 2500, 5000, 7500, 10000]
    records = []
    for (m, seed), series in runs.items():
        rows = {r["step"]:r for r in series}
        for a, b in zip(cuts, cuts[1:]):
            drop = rows[a]["validation_loss"] - rows[b]["validation_loss"]
            r = dict(model=m, seed=seed, start=a, end=b, drop=drop)
            for k in AXES:
                r["per_"+k] = drop / (rows[b][k] - rows[a][k])
            records.append(r)
    save("phases.csv", records)
    save("phase_summary.csv", grouped(records, ["model","start","end"],list(records[0])[4:]))


def factorial(runs):
    # Positive contrasts indicate lower loss for the larger dimension.
    records = []
    for i in range(len(next(iter(runs.values())))):
        for seed in SEEDS:
            losses = {m:runs[m,seed][i]["validation_loss"] for m in MODELS}
            gains = {f"width_{d}":losses[d+"1"]-losses[d+"3"] for d in "ABC"}
            gains.update({f"depth_{w}":losses["A"+w]-losses["C"+w] for w in "123"})
            records.append(dict(seed=seed, step=runs["A1",seed][i]["step"], **gains,
                                interaction=gains["width_A"]-gains["width_C"]))
    save("factorial.csv", records)
    save("factorial_summary.csv", grouped(records, ["step"], list(records[0])[2:]))


def secondary(runs):
    details, summary = targets(runs, TARGETS)
    save("targets.csv", details)
    save("target_summary.csv", summary)
    paired_targets(details)
    schedules(runs)
    budgets(runs)
    phases(runs)
    factorial(runs)
    endpoints(runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary-only", action="store_true")
    args = parser.parse_args()
    runs = load()
    primary, summary = targets(runs, TARGETS[:1])
    save("primary.csv", primary)
    save("primary_summary.csv", summary)
    for m in MODELS:
        print(m, [(r["step_lo"], r["step_hi"]) for r in primary if r["model"] == m])
    if not args.primary_only:
        secondary(runs)


if __name__ == "__main__":
    main()
