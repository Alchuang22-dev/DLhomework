"""Complete byte BPE tools supplied for HW3 Part One.

Pretoken boundaries use the GPT-2/CS336 pattern. Vocabulary entries and merge
pairs remain bytes, so even a token containing only part of a UTF-8 character
can be encoded and reconstructed losslessly.
"""

from functools import lru_cache
import json
from pathlib import Path

import regex


PATTERN = regex.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+")


def pretokenize(text):
    return PATTERN.findall(text)


def merge_tokens(tokens, pair):
    result = []
    position = 0
    while position < len(tokens):
        if position + 1 < len(tokens) and (tokens[position], tokens[position + 1]) == pair:
            result.append(pair[0] + pair[1])
            position += 2
        else:
            result.append(tokens[position])
            position += 1
    return tuple(result)


class ByteBPETokenizer:
    def __init__(self, vocab, merges):
        self.vocab = dict(vocab)
        self.merges = list(merges)
        self.ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        self.ids = {value: index for index, value in self.vocab.items()}

    @classmethod
    def byte_level(cls):
        """The baseline has one token for each of the 256 byte values."""
        return cls({index: bytes([index]) for index in range(256)}, [])

    @lru_cache(maxsize=131072)
    def encode_piece(self, piece):
        tokens = tuple(bytes([value]) for value in piece.encode("utf-8"))
        while len(tokens) > 1:
            candidates = [(self.ranks[pair], pair) for pair in zip(tokens, tokens[1:]) if pair in self.ranks]
            if not candidates:
                break
            _, pair = min(candidates)
            tokens = merge_tokens(tokens, pair)
        return tuple(self.ids[token] for token in tokens)

    def encode(self, text):
        return [index for piece in pretokenize(text) for index in self.encode_piece(piece)]

    def decode(self, ids, errors="strict"):
        return b"".join(self.vocab[int(index)] for index in ids).decode("utf-8", errors=errors)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "hw3-byte-bpe-v1",
            "vocab_hex": {str(index): value.hex() for index, value in self.vocab.items()},
            "merges_hex": [[left.hex(), right.hex()] for left, right in self.merges],
            "pretoken_pattern": PATTERN.pattern,
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            {int(index): bytes.fromhex(value) for index, value in payload["vocab_hex"].items()},
            [(bytes.fromhex(left), bytes.fromhex(right)) for left, right in payload["merges_hex"]],
        )

    def show(self, text):
        ids = self.encode(text)
        return {
            "text": text,
            "token_ids": ids,
            "token_bytes_hex": [self.vocab[index].hex() for index in ids],
            "token_display": [self.vocab[index].decode("utf-8", errors="backslashreplace") for index in ids],
            "decoded": self.decode(ids),
            "roundtrip_ok": self.decode(ids) == text,
        }
