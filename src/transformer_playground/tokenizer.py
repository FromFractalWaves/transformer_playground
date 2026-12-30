"""Character vocabulary fitted exclusively on training text."""

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class CharacterTokenizer:
    characters: str
    eos = 0
    unknown = 1

    @classmethod
    def fit(cls, chunks: Iterable[str]):
        alphabet = set()
        for chunk in chunks:
            alphabet.update(chunk)
        return cls("".join(sorted(alphabet)))

    def __post_init__(self):
        if len(self) > 65536 or len(set(self.characters)) != len(self.characters):
            raise ValueError("Expected unique characters fitting in uint16 IDs")
        # A dense Unicode lookup lets whole text batches be encoded at once.
        lookup = np.full(0x110000, self.unknown, dtype="<u2")
        for index, char in enumerate(self.characters, start=2):
            lookup[ord(char)] = index
        lookup.flags.writeable = False
        object.__setattr__(self, "_lookup", lookup)

    def __len__(self):
        return len(self.characters) + 2

    def encode(self, text: str) -> np.ndarray:
        points = np.frombuffer(text.encode("utf-32-le"), dtype="<u4")
        return self._lookup[points]

    def decode(self, ids) -> str:
        symbols = ["<eos>", "<unk>", *self.characters]
        return "".join(symbols[i] for i in ids)

    def pack(self, stories: list[str]) -> np.ndarray:
        # Preserve even empty stories. Replace only inserted separators with EOS.
        if not stories:
            return np.empty(0, dtype="<u2")
        tokens = self.encode("\0".join(stories) + "\0")
        ends = np.cumsum([len(story) + 1 for story in stories]) - 1
        tokens[ends] = self.eos
        return tokens
