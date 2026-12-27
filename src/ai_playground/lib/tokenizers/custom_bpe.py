"""Explicit and fast Byte-Level BPE & two-stage SuperBPE tokenizers.

Implements:
1. Standard byte-level BPE (within-word GPT-2 regex pretokenization).
2. Two-stage SuperBPE (Liu et al., Mar 2025, "Space Travel for Language Models"):
   - Stage 1 trains standard whitespace-splitting BPE up to `stage1_vocab_size`.
   - Stage 2 removes the whitespace boundary (splitting only on newlines and
     digit runs) and continues greedy BPE merging from the Stage-1 token stream
     so frequent multi-word phrases become single "superword" tokens.

Provides both:
- `use_fast=True`: HuggingFace Rust `tokenizers` backend for high-throughput
  dataset encoding.
- `use_fast=False`: explicit, readable pure-Python byte-level BPE encoder and
  decoder over the exact same `(vocab, merges)` rules, verified to match the
  fast backend bit-for-bit in unit tests.
"""

from __future__ import annotations

import heapq
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from tokenizers import Regex, Tokenizer as HFTokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel as ByteLevelPreTokenizer
from tokenizers.pre_tokenizers import Sequence as PreTokenizerSequence
from tokenizers.pre_tokenizers import Split
from tokenizers.trainers import BpeTrainer

EOT_TOKEN_STR = "<|endoftext|>"

# Byte-level BPE pretokenization regex (GPT-2 style, extended to Unicode letters
# via `[^\s0-9\W_]` so accented and non-ASCII letters stay attached to their words).
GPT2_PRETOKENIZE_PATTERN = (
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[^\s0-9\W_]+| ?[0-9]+| ?[^\s\w]+|\s+(?!\S)|\s+"""
)

# SuperBPE Stage-2 boundary regex: splits ONLY on newline runs and digit runs,
# preserving spaces inside chunks so BPE merges can cross whitespace boundaries.
SUPERBPE_SPLIT_PATTERN = r"\r?\n+|[0-9]+"


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2 reversible mapping from raw byte values (0..255) to printable Unicode chars."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


_BYTE_ENCODER = bytes_to_unicode()
_BYTE_DECODER = {v: k for k, v in _BYTE_ENCODER.items()}


def _split_isolated(pattern: str, text: str) -> list[str]:
    """Exact Python equivalent of HuggingFace Split(Regex(pattern), behavior='isolated')."""
    out: list[str] = []
    pos = 0
    for m in re.finditer(pattern, text):
        if m.start() > pos:
            out.append(text[pos : m.start()])
        out.append(m.group(0))
        pos = m.end()
    if pos < len(text):
        out.append(text[pos:])
    return out


def _pretokenize_explicit(text: str, mode: str) -> list[str]:
    """Split text into pretoken chunks matching the HuggingFace pre_tokenizer."""
    if not text:
        return []
    if mode == "bpe":
        return _split_isolated(GPT2_PRETOKENIZE_PATTERN, text)
    if mode == "superbpe":
        return _split_isolated(SUPERBPE_SPLIT_PATTERN, text)
    raise ValueError(f"Unsupported tokenizer mode: {mode}")


def _build_hf_pretokenizer(mode: str):
    if mode == "bpe":
        return PreTokenizerSequence(
            [
                Split(Regex(GPT2_PRETOKENIZE_PATTERN), behavior="isolated"),
                ByteLevelPreTokenizer(add_prefix_space=False, use_regex=False),
            ]
        )
    if mode == "superbpe":
        return PreTokenizerSequence(
            [
                Split(Regex(SUPERBPE_SPLIT_PATTERN), behavior="isolated"),
                ByteLevelPreTokenizer(add_prefix_space=False, use_regex=False),
            ]
        )
    raise ValueError(f"Unsupported tokenizer mode: {mode}")


def _encode_chunk_explicit(
    chunk: str,
    vocab: dict[str, int],
    merge_ranks: dict[tuple[str, str], int],
) -> list[int]:
    """Explicit, readable greedy lowest-rank BPE merge loop on one UTF-8 chunk."""
    symbols = [_BYTE_ENCODER[b] for b in chunk.encode("utf-8")]
    if len(symbols) <= 1:
        return [vocab[s] for s in symbols]

    while len(symbols) >= 2:
        best_rank: int | None = None
        best_pair: tuple[str, str] | None = None
        for i in range(len(symbols) - 1):
            pair = (symbols[i], symbols[i + 1])
            rank = merge_ranks.get(pair)
            if rank is not None and (best_rank is None or rank < best_rank):
                best_rank = rank
                best_pair = pair
        if best_pair is None:
            break
        a, b = best_pair
        merged = a + b
        new_symbols: list[str] = []
        i = 0
        n = len(symbols)
        while i < n:
            if i + 1 < n and symbols[i] == a and symbols[i + 1] == b:
                new_symbols.append(merged)
                i += 2
            else:
                new_symbols.append(symbols[i])
                i += 1
        symbols = new_symbols

    return [vocab[s] for s in symbols]


def _train_stage1_bpe(
    texts: Iterable[str],
    vocab_size: int,
    special_tokens: list[str],
) -> tuple[dict[str, int], list[tuple[str, str]]]:
    """Train byte-level BPE with whitespace-splitting pretokenization via Rust tokenizers."""
    hf = HFTokenizer(BPE())
    hf.pre_tokenizer = _build_hf_pretokenizer("bpe")
    hf.decoder = ByteLevelDecoder()

    initial_alphabet = [_BYTE_ENCODER[b] for b in range(256)]
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=special_tokens,
        initial_alphabet=initial_alphabet,
        show_progress=False,
    )
    hf.train_from_iterator(texts, trainer=trainer)

    raw = json.loads(hf.to_str())
    vocab: dict[str, int] = dict(raw["model"]["vocab"])
    raw_merges = raw["model"]["merges"]
    merges: list[tuple[str, str]] = []
    for m in raw_merges:
        if isinstance(m, list):
            merges.append((m[0], m[1]))
        else:
            a, b = m.split(" ")
            merges.append((a, b))
    return vocab, merges


def _continue_superbpe_stage2(
    texts: Iterable[str],
    stage1_vocab: dict[str, int],
    stage1_merges: list[tuple[str, str]],
    target_non_special_vocab: int,
    max_token_bytes: int = 32,
) -> tuple[dict[str, int], list[tuple[str, str]]]:
    """Continue BPE merges across whitespace boundaries from Stage-1 tokens (SuperBPE Stage 2).

    Uses an indexed chunk representation + lazy max-heap so only chunks containing
    the winning pair are touched at each merge step.
    """
    # Build fast Stage-1 encoder using Stage-1 vocab & merges with standard BPE pretokenization.
    stage1_hf = HFTokenizer(BPE(vocab=stage1_vocab, merges=stage1_merges))
    stage1_hf.pre_tokenizer = _build_hf_pretokenizer("bpe")

    # Tokenize corpus into Stage-2 cross-whitespace chunks (each chunk is a list of Stage-1 IDs).
    # Deduplicate identical chunks with multiplicity for faster pair updates.
    chunk_counter: Counter[tuple[int, ...]] = Counter()
    splitter = re.compile(SUPERBPE_SPLIT_PATTERN)
    batch_chunks: list[str] = []

    def _flush(buf: list[str]) -> None:
        if not buf:
            return
        for enc in stage1_hf.encode_batch(buf):
            ids = enc.ids
            if len(ids) >= 2:
                chunk_counter[tuple(ids)] += 1
        buf.clear()

    for text in texts:
        pos = 0
        for m in splitter.finditer(text):
            if m.start() > pos:
                seg = text[pos : m.start()]
                if len(seg) > 1:
                    batch_chunks.append(seg)
            pos = m.end()
        if pos < len(text):
            seg = text[pos:]
            if len(seg) > 1:
                batch_chunks.append(seg)
        if len(batch_chunks) >= 8192:
            _flush(batch_chunks)
    _flush(batch_chunks)

    # Mutable indexed tables
    chunks: list[list[int]] = []
    weights: list[int] = []
    pair_counts: dict[tuple[int, int], int] = defaultdict(int)
    pair_to_chunks: dict[tuple[int, int], set[int]] = defaultdict(set)

    for seq_tuple, w in chunk_counter.items():
        ci = len(chunks)
        seq = list(seq_tuple)
        chunks.append(seq)
        weights.append(w)
        for i in range(len(seq) - 1):
            p = (seq[i], seq[i + 1])
            pair_counts[p] += w
            pair_to_chunks[p].add(ci)

    vocab = dict(stage1_vocab)
    id_to_sym: dict[int, str] = {i: s for s, i in vocab.items()}
    id_to_nbytes: dict[int, int] = {i: len(s) for i, s in id_to_sym.items()}
    merges = list(stage1_merges)

    # Max-heap of (-count, id_a, id_b)
    heap: list[tuple[int, int, int]] = []
    for (a, b), c in pair_counts.items():
        if c >= 2 and id_to_nbytes[a] + id_to_nbytes[b] <= max_token_bytes:
            heap.append((-c, a, b))
    heapq.heapify(heap)

    next_id = max(vocab.values()) + 1
    while len(vocab) < target_non_special_vocab and heap:
        neg_c, a, b = heapq.heappop(heap)
        cur_c = pair_counts.get((a, b), 0)
        if cur_c < 2 or -neg_c != cur_c:
            continue
        if id_to_nbytes[a] + id_to_nbytes[b] > max_token_bytes:
            continue

        merged_sym = id_to_sym[a] + id_to_sym[b]
        if merged_sym in vocab:
            pair_counts[(a, b)] = 0
            continue

        new_id = next_id
        next_id += 1
        vocab[merged_sym] = new_id
        id_to_sym[new_id] = merged_sym
        id_to_nbytes[new_id] = id_to_nbytes[a] + id_to_nbytes[b]
        merges.append((id_to_sym[a], id_to_sym[b]))

        affected = pair_to_chunks.pop((a, b), None)
        pair_counts[(a, b)] = 0
        if not affected:
            continue

        touched_pairs: set[tuple[int, int]] = set()
        for ci in affected:
            seq = chunks[ci]
            w = weights[ci]
            n = len(seq)
            if n < 2:
                continue

            # Decrement all pairs in the old chunk
            for i in range(n - 1):
                p = (seq[i], seq[i + 1])
                if p != (a, b):
                    pair_counts[p] -= w
                    touched_pairs.add(p)

            # Merge (a, b) -> new_id left-to-right
            new_seq: list[int] = []
            i = 0
            while i < n:
                if i + 1 < n and seq[i] == a and seq[i + 1] == b:
                    new_seq.append(new_id)
                    i += 2
                else:
                    new_seq.append(seq[i])
                    i += 1
            chunks[ci] = new_seq

            # Increment all pairs in the updated chunk
            m_len = len(new_seq)
            for i in range(m_len - 1):
                p = (new_seq[i], new_seq[i + 1])
                pair_counts[p] += w
                pair_to_chunks[p].add(ci)
                touched_pairs.add(p)

        for p in touched_pairs:
            c = pair_counts.get(p, 0)
            if c >= 2 and id_to_nbytes[p[0]] + id_to_nbytes[p[1]] <= max_token_bytes:
                heapq.heappush(heap, (-c, p[0], p[1]))

    return vocab, merges


class CustomBPETokenizer:
    """Inspectable Byte-Level BPE / SuperBPE tokenizer with fast Rust and explicit Python paths."""

    def __init__(
        self,
        vocab: dict[str, int],
        merges: list[tuple[str, str]],
        mode: str = "bpe",
        stage1_vocab_size: int | None = None,
        eot_token_str: str = EOT_TOKEN_STR,
        use_fast: bool = True,
        name: str = "custom_bpe",
    ) -> None:
        if mode not in {"bpe", "superbpe"}:
            raise ValueError(f"Unsupported mode: {mode}")
        if eot_token_str not in vocab:
            raise ValueError(f"Missing special EOT token {eot_token_str!r} in vocab")

        self.vocab = dict(vocab)
        self.id_to_token = {i: s for s, i in self.vocab.items()}
        self.merges = [(a, b) for a, b in merges]
        self.merge_ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        self.mode = mode
        self.stage1_vocab_size = stage1_vocab_size
        self.eot_token_str = eot_token_str
        self._eot_id = self.vocab[eot_token_str]
        self.use_fast = use_fast
        self.name = name

        # Build Rust fast tokenizer over the exact same (vocab, merges, pre_tokenizer).
        self._hf = HFTokenizer(BPE(vocab=self.vocab, merges=self.merges))
        self._hf.pre_tokenizer = _build_hf_pretokenizer(self.mode)
        self._hf.decoder = ByteLevelDecoder()

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def eot_token(self) -> int:
        return self._eot_id

    @classmethod
    def train(
        cls,
        texts: list[str],
        vocab_size: int = 8192,
        mode: str = "bpe",
        stage1_vocab_size: int | None = None,
        max_token_bytes: int = 32,
        name: str | None = None,
    ) -> CustomBPETokenizer:
        """Train a standard byte-level BPE or two-stage SuperBPE tokenizer from text."""
        if vocab_size < 257:
            raise ValueError("vocab_size must be at least 257 (256 bytes + EOT)")

        non_special_target = vocab_size - 1  # Reserve 1 slot for <|endoftext|>

        if mode == "bpe":
            vocab, merges = _train_stage1_bpe(
                texts=texts,
                vocab_size=non_special_target,
                special_tokens=[],
            )
            stage1_size = None
        elif mode == "superbpe":
            stage1_size = stage1_vocab_size or int(non_special_target * 0.75)
            if not (256 <= stage1_size < non_special_target):
                raise ValueError(
                    f"stage1_vocab_size ({stage1_size}) must be in [256, {non_special_target - 1}]"
                )
            s1_vocab, s1_merges = _train_stage1_bpe(
                texts=texts,
                vocab_size=stage1_size,
                special_tokens=[],
            )
            vocab, merges = _continue_superbpe_stage2(
                texts=texts,
                stage1_vocab=s1_vocab,
                stage1_merges=s1_merges,
                target_non_special_vocab=non_special_target,
                max_token_bytes=max_token_bytes,
            )
        else:
            raise ValueError(f"Unsupported mode: {mode}")

        # Append <|endoftext|> at the final slot so non-special IDs stay contiguous 0..V-2.
        eot_id = len(vocab)
        vocab[EOT_TOKEN_STR] = eot_id

        tok_name = name or f"{mode}_{len(vocab)}"
        return cls(
            vocab=vocab,
            merges=merges,
            mode=mode,
            stage1_vocab_size=stage1_size,
            eot_token_str=EOT_TOKEN_STR,
            use_fast=True,
            name=tok_name,
        )

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        if self.use_fast:
            return self._hf.encode(text, add_special_tokens=False).ids
        ids: list[int] = []
        for chunk in _pretokenize_explicit(text, self.mode):
            ids.extend(_encode_chunk_explicit(chunk, self.vocab, self.merge_ranks))
        return ids

    def encode_batch(self, texts: list[str], num_threads: int = 8) -> list[list[int]]:
        if not texts:
            return []
        if self.use_fast:
            return [enc.ids for enc in self._hf.encode_batch(texts, add_special_tokens=False)]
        return [self.encode(t) for t in texts]

    def decode(self, ids: list[int]) -> str:
        if not ids:
            return ""
        if self.use_fast:
            # Filter EOT tokens cleanly or decode explicitly so EOT renders predictably.
            if self._eot_id in ids:
                return self._decode_explicit(ids)
            return self._hf.decode(ids, skip_special_tokens=False)
        return self._decode_explicit(ids)

    def _decode_explicit(self, ids: list[int]) -> str:
        parts: list[str] = []
        byte_buf = bytearray()
        for tid in ids:
            if tid == self._eot_id:
                if byte_buf:
                    parts.append(byte_buf.decode("utf-8", errors="replace"))
                    byte_buf.clear()
                parts.append(self.eot_token_str)
                continue
            sym = self.id_to_token[tid]
            for ch in sym:
                byte_buf.append(_BYTE_DECODER[ch])
        if byte_buf:
            parts.append(byte_buf.decode("utf-8", errors="replace"))
        return "".join(parts)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "ai_playground_custom_bpe_v1",
            "name": self.name,
            "mode": self.mode,
            "vocab_size": self.vocab_size,
            "stage1_vocab_size": self.stage1_vocab_size,
            "eot_token_str": self.eot_token_str,
            "vocab": self.vocab,
            "merges": [[a, b] for a, b in self.merges],
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path, use_fast: bool = True) -> CustomBPETokenizer:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            vocab=payload["vocab"],
            merges=[(a, b) for a, b in payload["merges"]],
            mode=payload["mode"],
            stage1_vocab_size=payload.get("stage1_vocab_size"),
            eot_token_str=payload.get("eot_token_str", EOT_TOKEN_STR),
            use_fast=use_fast,
            name=payload.get("name", Path(path).stem),
        )

    def inspect_superwords(self, limit: int = 25) -> list[str]:
        """Return the earliest learned multi-word (cross-whitespace) tokens."""
        space_ch = _BYTE_ENCODER[ord(" ")]
        out: list[str] = []
        for a, b in self.merges:
            sym = a + b
            # Contains a space after the first character (crosses a word boundary)
            if space_ch in sym[1:]:
                raw_bytes = bytes(_BYTE_DECODER[c] for c in sym)
                out.append(raw_bytes.decode("utf-8", errors="replace"))
                if len(out) >= limit:
                    break
        return out
