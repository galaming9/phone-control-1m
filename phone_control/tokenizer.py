"""Pure-Python Byte-Level BPE Tokenizer with guaranteed zero-UNK UTF-8 round-trip."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from typing import Iterable

from .config import SPECIAL_TOKENS

_PRETOKEN_RE = re.compile(r"\r?\n|[0-9]| ?[A-Za-z_]+| ?[^\sA-Za-z0-9_]+|\s+")


def _build_special_regex(special_tokens: list[str]) -> re.Pattern[str]:
    ordered = sorted(special_tokens, key=len, reverse=True)
    return re.compile("(" + "|".join(re.escape(tok) for tok in ordered) + ")")


def _merge_tuple(word: tuple[int, ...], pair: tuple[int, int], new_id: int) -> tuple[int, ...]:
    a, b = pair
    n = len(word)
    if n < 2:
        return word
    out: list[int] = []
    i = 0
    while i < n:
        if i + 1 < n and word[i] == a and word[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)


class ByteBPETokenizer:
    """Compact byte-level BPE tokenizer preserving special tokens verbatim.

    ID layout:
    - 0 .. len(special_tokens)-1 : special tokens (never merged across)
    - byte_offset .. byte_offset+255 : raw bytes 0..255
    - byte_offset+256 .. vocab_size-1 : learned BPE merges
    """

    def __init__(
        self,
        special_tokens: list[str] | None = None,
        merges: list[tuple[int, int]] | None = None,
    ) -> None:
        self.special_tokens: list[str] = list(special_tokens if special_tokens is not None else SPECIAL_TOKENS)
        self.special_to_id: dict[str, int] = {tok: idx for idx, tok in enumerate(self.special_tokens)}
        self.id_to_special: dict[int, str] = {idx: tok for idx, tok in enumerate(self.special_tokens)}
        self.byte_offset: int = len(self.special_tokens)
        self.base_vocab_size: int = self.byte_offset + 256
        self._special_re = _build_special_regex(self.special_tokens)

        self.merges: list[tuple[int, int]] = []
        self.merge_ranks: dict[tuple[int, int], tuple[int, int]] = {}  # pair -> (rank, new_id)
        self.token_bytes: dict[int, bytes] = {
            self.byte_offset + b: bytes([b]) for b in range(256)
        }
        self._chunk_cache: dict[str, tuple[int, ...]] = {}
        if merges:
            self._set_merges(merges)

    def _set_merges(self, merges: list[tuple[int, int]]) -> None:
        self.merges = [(int(a), int(b)) for a, b in merges]
        self.merge_ranks = {}
        self.token_bytes = {self.byte_offset + b: bytes([b]) for b in range(256)}
        for rank, (a, b) in enumerate(self.merges):
            new_id = self.base_vocab_size + rank
            self.merge_ranks[(a, b)] = (rank, new_id)
            self.token_bytes[new_id] = self.token_bytes[a] + self.token_bytes[b]
        self._chunk_cache.clear()

    @property
    def vocab_size(self) -> int:
        return self.base_vocab_size + len(self.merges)

    @property
    def pad_id(self) -> int:
        return self.special_to_id["<PAD>"]

    @property
    def bos_id(self) -> int:
        return self.special_to_id["<BOS>"]

    @property
    def eos_id(self) -> int:
        return self.special_to_id["<EOS>"]

    @property
    def act_id(self) -> int:
        return self.special_to_id["<ACT>"]

    def train(self, texts: Iterable[str], vocab_size: int = 1152, min_freq: int = 2) -> "ByteBPETokenizer":
        """Train BPE merges on `texts` up to `vocab_size`."""
        if vocab_size < self.base_vocab_size:
            raise ValueError(f"vocab_size ({vocab_size}) must be >= {self.base_vocab_size}")
        target_merges = vocab_size - self.base_vocab_size

        word_freqs: Counter[tuple[int, ...]] = Counter()
        offset = self.byte_offset
        for text in texts:
            if not text:
                continue
            for segment in self._special_re.split(text):
                if not segment or segment in self.special_to_id:
                    continue
                for chunk in _PRETOKEN_RE.findall(segment):
                    if len(chunk) == 1 and "0" <= chunk <= "9":
                        continue
                    raw = chunk.encode("utf-8")
                    if raw:
                        word_freqs[tuple(offset + b for b in raw)] += 1

        words: list[tuple[int, ...]] = list(word_freqs.keys())
        freqs: list[int] = [word_freqs[w] for w in words]

        pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        pair_to_words: dict[tuple[int, int], set[int]] = defaultdict(set)
        for wi, w in enumerate(words):
            f = freqs[wi]
            for i in range(len(w) - 1):
                p = (w[i], w[i + 1])
                pair_counts[p] += f
                pair_to_words[p].add(wi)

        merges: list[tuple[int, int]] = []
        for rank in range(target_merges):
            if not pair_counts:
                break
            best_pair, best_freq = max(pair_counts.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))
            if best_freq < min_freq:
                break

            new_id = self.base_vocab_size + rank
            merges.append(best_pair)

            affected = list(pair_to_words.pop(best_pair, ()))
            pair_counts.pop(best_pair, None)

            for wi in affected:
                old_w = words[wi]
                if len(old_w) < 2:
                    continue
                new_w = _merge_tuple(old_w, best_pair, new_id)
                if new_w == old_w:
                    continue
                f = freqs[wi]

                # Decrement old pairs
                for i in range(len(old_w) - 1):
                    p = (old_w[i], old_w[i + 1])
                    if p != best_pair:
                        new_c = pair_counts.get(p, 0) - f
                        if new_c <= 0:
                            pair_counts.pop(p, None)
                            s = pair_to_words.get(p)
                            if s is not None:
                                s.discard(wi)
                                if not s:
                                    pair_to_words.pop(p, None)
                        else:
                            pair_counts[p] = new_c
                            s = pair_to_words.get(p)
                            if s is not None:
                                s.discard(wi)

                words[wi] = new_w

                # Re-add old remaining words carefully: rebuild counts for new_w
                # Since discarded `wi` above, re-adding every pair in new_w is exact.
                for i in range(len(new_w) - 1):
                    p = (new_w[i], new_w[i + 1])
                    pair_counts[p] += f
                    pair_to_words[p].add(wi)

        self._set_merges(merges)
        return self

    def _encode_chunk(self, chunk: str) -> tuple[int, ...]:
        cached = self._chunk_cache.get(chunk)
        if cached is not None:
            return cached
        offset = self.byte_offset
        tokens = tuple(offset + b for b in chunk.encode("utf-8"))
        if len(tokens) >= 2 and self.merge_ranks:
            ranks = self.merge_ranks
            while len(tokens) >= 2:
                best_pair: tuple[int, int] | None = None
                best_rank = 1 << 30
                best_new_id = -1
                for i in range(len(tokens) - 1):
                    pair = (tokens[i], tokens[i + 1])
                    info = ranks.get(pair)
                    if info is not None and info[0] < best_rank:
                        best_rank, best_new_id = info
                        best_pair = pair
                if best_pair is None:
                    break
                tokens = _merge_tuple(tokens, best_pair, best_new_id)
        if len(self._chunk_cache) < 65536:
            self._chunk_cache[chunk] = tokens
        return tokens

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        """Encode UTF-8 text and special tokens into token IDs."""
        ids: list[int] = []
        if add_bos:
            ids.append(self.bos_id)
        if text:
            for segment in self._special_re.split(text):
                if not segment:
                    continue
                sid = self.special_to_id.get(segment)
                if sid is not None:
                    ids.append(sid)
                    continue
                for chunk in _PRETOKEN_RE.findall(segment):
                    ids.extend(self._encode_chunk(chunk))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = False) -> str:
        """Decode token IDs back into UTF-8 text."""
        parts: list[str] = []
        byte_buf = bytearray()
        for tid in ids:
            tid_int = int(tid)
            sp = self.id_to_special.get(tid_int)
            if sp is not None:
                if byte_buf:
                    parts.append(byte_buf.decode("utf-8", errors="replace"))
                    byte_buf.clear()
                if not skip_special_tokens:
                    parts.append(sp)
                continue
            tb = self.token_bytes.get(tid_int)
            if tb is not None:
                byte_buf.extend(tb)
        if byte_buf:
            parts.append(byte_buf.decode("utf-8", errors="replace"))
        return "".join(parts)

    def to_dict(self) -> dict:
        return {
            "version": 1,
            "special_tokens": list(self.special_tokens),
            "merges": [[a, b] for a, b in self.merges],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ByteBPETokenizer":
        merges = [(int(pair[0]), int(pair[1])) for pair in data.get("merges", [])]
        return cls(special_tokens=list(data["special_tokens"]), merges=merges)

    def save(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ByteBPETokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)
