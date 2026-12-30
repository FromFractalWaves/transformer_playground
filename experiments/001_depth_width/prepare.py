"""Prepare the pinned TinyStories splits. Run from the repository root."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from datasets import load_dataset

from transformer_playground.tokenizer import CharacterTokenizer

SOURCE = "roneneldan/TinyStories"
REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
OUTPUT = Path("data/tinystories")


def batches(split):
    for batch in split.iter(batch_size=2048):
        yield batch["text"]


def write_split(path, split, tokenizer):
    digest = hashlib.sha256()
    count = unknown = 0
    with path.open("wb") as stream:
        for stories in batches(split):
            ids = tokenizer.pack(stories)
            stream.write(ids)
            digest.update(ids)
            count += ids.size
            unknown += int(np.count_nonzero(ids == tokenizer.unknown))
    return dict(stories=len(split), tokens=count, unknown=unknown,
                unknown_fraction=unknown / max(1, count - len(split)),
                sha256=digest.hexdigest())


def main():
    if OUTPUT.exists():
        raise SystemExit(f"{OUTPUT} already exists. Move it aside before rebuilding.")
    dataset = load_dataset(SOURCE, revision=REVISION)
    tokenizer = CharacterTokenizer.fit("".join(batch) for batch in batches(dataset["train"]))
    metadata = dict(source=SOURCE, revision=REVISION, characters=tokenizer.characters,
                    vocab_size=len(tokenizer), eos=tokenizer.eos, unknown=tokenizer.unknown,
                    dtype="<u2", splits={})
    OUTPUT.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT.parent) as tmp:
        cache = Path(tmp) / "cache"
        cache.mkdir()
        for name in ("train", "validation"):
            stats = write_split(cache / f"{name}.bin", dataset[name], tokenizer)
            metadata["splits"][name] = stats
            print(name, stats)
        expected = json.loads(Path(__file__).with_name("manifest.json").read_text())
        if metadata != expected:
            raise ValueError("Prepared data differs from the pinned experiment manifest")
        (cache / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
        cache.rename(OUTPUT)
    print("Vocabulary size", len(tokenizer))


if __name__ == "__main__":
    main()
