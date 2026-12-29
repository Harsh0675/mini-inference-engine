"""Byte-level BPE tokenizer, built from the model's tokenizer.json."""
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

from engine.loader import read_json

DEFAULT_SYSTEM = "You are a helpful AI assistant named SmolLM, trained by Hugging Face"
CONTRACTIONS = ("'s", "'t", "'re", "'ve", "'m", "'ll", "'d")
NOT_SPACE = "\x1c\x1d\x1e\x1f"  # str.isspace() accepts these; the reference does not


def _byte_alphabet() -> dict[int, str]:
    """GPT-2's table: every byte gets a printable character."""
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    table = {b: chr(b) for b in printable}
    others = [b for b in range(256) if b not in table]
    for n, b in enumerate(others):
        table[b] = chr(256 + n)
    return table


def _kind(ch: str) -> str:
    if ch.isspace() and ch not in NOT_SPACE:
        return "space"
    category = unicodedata.category(ch)[0]
    return category if category in "LN" else "other"


def _split_words(text: str) -> list[str]:
    """GPT-2 word splitting: contractions, letter runs, number runs, symbol runs, spaces."""
    words, i, n = [], 0, len(text)
    while i < n:
        contraction = next((c for c in CONTRACTIONS if text.startswith(c, i)), None)
        if contraction:
            words.append(contraction)
            i += len(contraction)
            continue
        start = i
        # A single plain space belongs to the word that follows it.
        body = i + 1 if text[i] == " " and i + 1 < n and _kind(text[i + 1]) != "space" else i
        kind = _kind(text[body])
        end = body + 1
        while end < n and _kind(text[end]) == kind:
            end += 1
        # A run of spaces leaves its last one for the next word.
        if kind == "space" and end < n and end - start > 1:
            end -= 1
        words.append(text[start:end])
        i = end
    return words


def _split_digits(text: str) -> list[str]:
    """Cut every number character out on its own."""
    pieces, last = [], 0
    for i, ch in enumerate(text):
        if unicodedata.category(ch)[0] == "N":
            if i > last:
                pieces.append(text[last:i])
            pieces.append(ch)
            last = i + 1
    if last < len(text):
        pieces.append(text[last:])
    return pieces


class Tokenizer:
    def __init__(self, model_dir: Path):
        data = read_json(Path(model_dir) / "tokenizer.json", ("model", "added_tokens"))
        self._vocab: dict[str, int] = data["model"]["vocab"]
        merges = [m.split(" ") if isinstance(m, str) else m for m in data["model"]["merges"]]
        self._ranks = {(a, b): rank for rank, (a, b) in enumerate(merges)}
        self._added = {t["content"]: t["id"] for t in data["added_tokens"]}
        longest_first = sorted(self._added, key=len, reverse=True)
        self._added_re = re.compile("(" + "|".join(map(re.escape, longest_first)) + ")")
        self._byte_to_char = _byte_alphabet()
        char_to_byte = {c: b for b, c in self._byte_to_char.items()}
        self._bytes = {i: bytes(char_to_byte[c] for c in t) for t, i in self._vocab.items()
                       if all(c in char_to_byte for c in t)}
        self._bytes.update({i: t.encode("utf-8") for t, i in self._added.items()})
        self.eos_id = self._added["<|im_end|>"]
        self._bpe = lru_cache(maxsize=10_000)(self._merge)

    def _merge(self, word: str) -> tuple[int, ...]:
        parts = list(word)
        while len(parts) > 1:
            pairs = [(self._ranks.get((a, b), float("inf")), i)
                     for i, (a, b) in enumerate(zip(parts, parts[1:]))]
            rank, i = min(pairs)
            if rank == float("inf"):
                break
            parts[i:i + 2] = [parts[i] + parts[i + 1]]
        # A few rare bytes have no token; the reference drops them too.
        return tuple(self._vocab[p] for p in parts if p in self._vocab)

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for n, chunk in enumerate(self._added_re.split(text)):
            if n % 2:  # odd positions are the added tokens themselves
                ids.append(self._added[chunk])
                continue
            for piece in _split_digits(chunk):
                for word in _split_words(piece):
                    mapped = "".join(self._byte_to_char[b] for b in word.encode("utf-8", "replace"))
                    ids.extend(self._bpe(mapped))
        return ids

    def token_bytes(self, token_id: int) -> bytes:
        return self._bytes.get(token_id, b"")

    def decode(self, ids: list[int]) -> str:
        return b"".join(map(self.token_bytes, ids)).decode("utf-8", "replace")

    def chat_prompt(self, messages: list[dict]) -> str:
        if messages and messages[0]["role"] != "system":
            messages = [{"role": "system", "content": DEFAULT_SYSTEM}, *messages]
        turns = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        return turns + "<|im_start|>assistant\n"
