import hashlib
import json

import numpy as np
import pytest
import torch

from transformer_playground.data import Seeds, Windows, load_cache
from transformer_playground.tokenizer import CharacterTokenizer


def test_character_mapping():
    stories = ["A a!\n", "é😀\0", ""]
    vocab = CharacterTokenizer.fit(stories)
    assert vocab == CharacterTokenizer.fit(reversed(stories))
    assert vocab.characters == "".join(sorted(set("".join(stories))))
    for story in stories:
        assert vocab.decode(vocab.encode(story)) == story
    assert vocab.encode("Ω").tolist() == [vocab.unknown]
    assert vocab.decode(vocab.pack(stories)) == "A a!\n<eos>é😀\0<eos><eos>"


def test_boundary_and_shift():
    vocab = CharacterTokenizer.fit(["ab", "cd"])
    tokens = vocab.pack(["ab", "cd"])
    windows = Windows(tokens, seed=1, context=3)
    x, y = windows.batch(np.array([0, 2]))
    assert x.dtype == y.dtype == torch.long
    assert x.shape == y.shape == (2, 3)
    assert vocab.decode(x[0]) == "ab<eos>"
    assert vocab.decode(y[0]) == "b<eos>c"
    assert vocab.decode(y[1]) == "cd<eos>"
    for start in [-1, 3]:
        with pytest.raises(IndexError):
            windows.batch(np.array([start]))
    with pytest.raises(ValueError):
        Windows(tokens, seed=0, context=6)
    assert Windows(tokens, seed=0, context=5).sample_starts(2).tolist() == [0, 0]


def test_independent_sampling_and_resume():
    def simulate(replicate, width, frequency):
        seeds = Seeds.for_replicate(replicate)
        torch.manual_seed(seeds.initialization)
        torch.nn.Linear(width, width)
        train = Windows(np.arange(1000), seeds.training)
        validation = Windows(np.arange(500), seeds.validation)
        fixed = validation.sample_starts(8)
        indices = []
        for step in range(5):
            indices.extend(train.sample_starts(4))
            if step % frequency == 0:
                validation.batch(fixed)
        state = train.rng.bit_generator.state
        following = train.sample_starts(4)
        train.rng.bit_generator.state = state
        np.testing.assert_array_equal(following, train.sample_starts(4))
        return indices, fixed.tolist()

    baseline = simulate(11, 64, 1)
    assert baseline == simulate(11, 256, 3)
    other = simulate(22, 128, 2)
    assert baseline[0] != other[0]
    assert baseline[1] == other[1]


def test_cache_integrity(tmp_path):
    vocab = CharacterTokenizer.fit(["abc"])
    tokens = vocab.pack(["abc"])
    stats = {"tokens": len(tokens), "sha256": hashlib.sha256(tokens).hexdigest()}
    manifest = dict(characters=vocab.characters, vocab_size=len(vocab), eos=0,
                    unknown=1, dtype="<u2", splits=dict(train=stats, validation=stats))
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    for name in manifest["splits"]:
        tokens.tofile(tmp_path / f"{name}.bin")
    restored, streams = load_cache(tmp_path)
    assert restored == vocab
    np.testing.assert_array_equal(streams["train"], tokens)
    tokens[::-1].tofile(tmp_path / "validation.bin")
    with pytest.raises(ValueError, match="Invalid validation cache"):
        load_cache(tmp_path)
