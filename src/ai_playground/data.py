"""Dataset download, tokenization, and memmap batch loader."""

from __future__ import annotations

import argparse
import pickle
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from tqdm import tqdm

from ai_playground.lib.tokenizers import CharTokenizer, CustomBPETokenizer, GPT2BPETokenizer, Tokenizer

TINYSHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)
WIKITEXT103_BASE_URL = (
    "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1"
)
WIKITEXT103_TRAIN_SHARDS = [
    "train-00000-of-00002.parquet",
    "train-00001-of-00002.parquet",
]
WIKITEXT103_VAL_SHARDS = [
    "validation-00000-of-00001.parquet",
]
FINEWEB_EDU_BASE_URL = (
    "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT"
)
FINEWEB_EDU_SHARDS = [
    "000_00000.parquet",
]


def download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"Downloading {url} -> {dest}")
        tmp = dest.with_suffix(dest.suffix + ".part")
        pbar: tqdm | None = None

        def _reporthook(block_num: int, block_size: int, total_size: int) -> None:
            nonlocal pbar
            if pbar is None and total_size > 0:
                pbar = tqdm(total=total_size, unit="B", unit_scale=True, desc=dest.name)
            if pbar is not None:
                downloaded = min(block_num * block_size, total_size)
                pbar.update(max(0, downloaded - pbar.n))

        try:
            urllib.request.urlretrieve(url, tmp, reporthook=_reporthook)
        finally:
            if pbar is not None:
                pbar.close()
        tmp.rename(dest)
    return dest


def _encode_parquet_shards(
    shard_paths: list[Path],
    tokenizer: Tokenizer,
    out_bin: Path,
    text_column: str = "text",
) -> tuple[int, int]:
    """Stream text rows from parquet shards, encode to uint16 binary, return (n_tokens, n_bytes)."""
    total_tokens = 0
    total_bytes = 0
    buf: list[int] = []
    flush_threshold = 2_000_000
    encode_batch = getattr(tokenizer, "encode_batch", None)

    with open(out_bin, "wb") as fout:
        for path in shard_paths:
            pf = pq.ParquetFile(path)
            pbar = tqdm(total=pf.metadata.num_rows, desc=f"Tokenizing {path.name}", unit="rows")
            for batch in pf.iter_batches(batch_size=4096, columns=[text_column]):
                rows = [r for r in batch.column(0).to_pylist() if r]
                if rows:
                    if encode_batch is not None:
                        # Group rows into ~64KB chunks so cross-row newlines stay intact while using all CPU cores.
                        chunks: list[str] = []
                        cur: list[str] = []
                        cur_len = 0
                        for r in rows:
                            cur.append(r)
                            cur_len += len(r)
                            if cur_len >= 65536:
                                chunks.append("".join(cur))
                                cur.clear()
                                cur_len = 0
                        if cur:
                            chunks.append("".join(cur))
                        for c in chunks:
                            total_bytes += len(c.encode("utf-8"))
                        for ids in encode_batch(chunks, num_threads=8):
                            buf.extend(ids)
                            total_tokens += len(ids)
                    else:
                        chunk = "".join(rows)
                        total_bytes += len(chunk.encode("utf-8"))
                        ids = tokenizer.encode(chunk)
                        buf.extend(ids)
                        total_tokens += len(ids)
                    if len(buf) >= flush_threshold:
                        np.asarray(buf, dtype=np.uint16).tofile(fout)
                        buf.clear()
                pbar.update(len(batch))
            pbar.close()
        if buf:
            np.asarray(buf, dtype=np.uint16).tofile(fout)
            buf.clear()

    return total_tokens, total_bytes


def _encode_parquet_split(
    shard_paths: list[Path],
    tokenizer: Tokenizer,
    train_bin: Path,
    val_bin: Path,
    val_target_tokens: int = 2_000_000,
    text_column: str = "text",
) -> tuple[int, int, int]:
    """Stream parquet documents into val.bin (first ~val_target_tokens) and train.bin.

    Appends the tokenizer's EOT token between documents when available and uses
    multithreaded batch encoding when supported by the tokenizer.
    """
    n_train = 0
    n_val = 0
    val_bytes = 0
    train_buf: list[int] = []
    val_buf: list[int] = []
    flush_threshold = 2_000_000
    eot = getattr(tokenizer, "eot_token", None)
    encode_batch = getattr(tokenizer, "encode_batch", None)

    with open(val_bin, "wb") as fval, open(train_bin, "wb") as ftrain:
        for path in shard_paths:
            pf = pq.ParquetFile(path)
            pbar = tqdm(total=pf.metadata.num_rows, desc=f"Tokenizing {path.name}", unit="docs")
            for batch in pf.iter_batches(batch_size=2048, columns=[text_column]):
                docs = [r for r in batch.column(0).to_pylist() if r]
                if not docs:
                    pbar.update(len(batch))
                    continue
                if encode_batch is not None:
                    encoded_docs = encode_batch(docs, num_threads=8)
                else:
                    encoded_docs = [tokenizer.encode(d) for d in docs]

                for doc_text, ids in zip(docs, encoded_docs):
                    if eot is not None:
                        ids.append(eot)
                    if n_val < val_target_tokens:
                        val_buf.extend(ids)
                        n_val += len(ids)
                        val_bytes += len(doc_text.encode("utf-8"))
                        if len(val_buf) >= flush_threshold:
                            np.asarray(val_buf, dtype=np.uint16).tofile(fval)
                            val_buf.clear()
                    else:
                        train_buf.extend(ids)
                        n_train += len(ids)
                        if len(train_buf) >= flush_threshold:
                            np.asarray(train_buf, dtype=np.uint16).tofile(ftrain)
                            train_buf.clear()
                pbar.update(len(batch))
            pbar.close()

        if val_buf:
            np.asarray(val_buf, dtype=np.uint16).tofile(fval)
            val_buf.clear()
        if train_buf:
            np.asarray(train_buf, dtype=np.uint16).tofile(ftrain)
            train_buf.clear()

    return n_train, n_val, val_bytes


def _stream_fineweb_train_docs(
    parquet_path: Path,
    skip_docs: int = 5000,
    max_bytes: int = 64_000_000,
    text_column: str = "text",
) -> list[str]:
    """Read clean FineWeb-Edu training documents while skipping the validation prefix."""
    pf = pq.ParquetFile(parquet_path)
    docs: list[str] = []
    seen_docs = 0
    total_bytes = 0
    for batch in pf.iter_batches(batch_size=2048, columns=[text_column]):
        for doc in batch.column(0).to_pylist():
            if not doc:
                continue
            seen_docs += 1
            if seen_docs <= skip_docs:
                continue
            docs.append(doc)
            total_bytes += len(doc.encode("utf-8"))
            if total_bytes >= max_bytes:
                return docs
    return docs


def prepare_fineweb_tokenizer(
    name: str,
    mode: str = "bpe",
    vocab_size: int = 8192,
    stage1_vocab_size: int | None = None,
    train_bytes: int = 64_000_000,
    stage2_bytes: int = 24_000_000,
    data_root: str | Path = "data",
) -> CustomBPETokenizer:
    """Load or train a CustomBPETokenizer on the FineWeb-Edu training split (zero val leakage)."""
    tok_dir = Path(data_root) / "tokenizers"
    tok_path = tok_dir / f"{name}.json"
    if tok_path.exists():
        return CustomBPETokenizer.load(tok_path)

    raw_parquet = Path(data_root) / "fineweb_edu" / "raw" / FINEWEB_EDU_SHARDS[0]
    if not raw_parquet.exists():
        download_file(f"{FINEWEB_EDU_BASE_URL}/{FINEWEB_EDU_SHARDS[0]}", raw_parquet)

    print(
        f"Training tokenizer '{name}' (mode={mode}, vocab={vocab_size}) "
        f"on FineWeb-Edu train split..."
    )
    budget = stage2_bytes if mode == "superbpe" else train_bytes
    docs = _stream_fineweb_train_docs(raw_parquet, skip_docs=5000, max_bytes=budget)
    tok = CustomBPETokenizer.train(
        texts=docs,
        vocab_size=vocab_size,
        mode=mode,
        stage1_vocab_size=stage1_vocab_size,
        name=name,
    )
    tok.save(tok_path)
    print(f"Saved tokenizer '{name}' (vocab={tok.vocab_size}) -> {tok_path}")
    return tok


CUSTOM_TOKENIZER_SPECS: dict[str, dict] = {
    "bpe8k": {
        "tok_name": "bpe_8k_fineweb",
        "mode": "bpe",
        "vocab_size": 8192,
        "stage1_vocab_size": None,
    },
    "superbpe8k": {
        "tok_name": "superbpe_8k_fineweb",
        "mode": "superbpe",
        "vocab_size": 8192,
        "stage1_vocab_size": 6144,
    },
    "superbpe16k": {
        "tok_name": "superbpe_16k_fineweb",
        "mode": "superbpe",
        "vocab_size": 16384,
        "stage1_vocab_size": 12288,
    },
}


def prepare_dataset(
    name: str = "shakespeare_char",
    data_root: str | Path = "data",
    tokenizer: Tokenizer | None = None,
    train_ratio: float = 0.9,
) -> tuple[Path, Tokenizer]:
    """Prepare train.bin, val.bin, and meta.pkl for supported datasets."""
    out_dir = Path(data_root) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    train_bin = out_dir / "train.bin"
    val_bin = out_dir / "val.bin"
    meta_path = out_dir / "meta.pkl"

    if train_bin.exists() and val_bin.exists() and meta_path.exists():
        return out_dir, load_tokenizer_from_meta(meta_path)

    if name in {"shakespeare_char", "shakespeare"}:
        txt_path = download_file(TINYSHAKESPEARE_URL, out_dir / "input.txt")
        text = txt_path.read_text(encoding="utf-8")
        print(f"Dataset '{name}' length: {len(text):,} characters")

        if tokenizer is None:
            tokenizer = CharTokenizer.from_text(text) if name == "shakespeare_char" else GPT2BPETokenizer("gpt2")

        split_idx = int(len(text) * train_ratio)
        train_text, val_text = text[:split_idx], text[split_idx:]
        train_ids = np.array(tokenizer.encode(train_text), dtype=np.uint16)
        val_ids = np.array(tokenizer.encode(val_text), dtype=np.uint16)
        train_ids.tofile(train_bin)
        val_ids.tofile(val_bin)

        val_bytes = len(val_text.encode("utf-8"))
        bytes_per_token = val_bytes / max(len(val_ids), 1)
        _save_meta(meta_path, tokenizer, bytes_per_token, len(train_ids), len(val_ids))
        print(
            f"Prepared {out_dir}: vocab_size={tokenizer.vocab_size:,}, "
            f"train={len(train_ids):,} tokens, val={len(val_ids):,} tokens, "
            f"bytes/token={bytes_per_token:.3f}"
        )
        return out_dir, tokenizer

    if name == "wikitext103" or name.startswith("wikitext103_"):
        if tokenizer is None:
            suffix = name[len("wikitext103_") :] if name.startswith("wikitext103_") else ""
            if suffix in CUSTOM_TOKENIZER_SPECS:
                spec = CUSTOM_TOKENIZER_SPECS[suffix]
                tokenizer = prepare_fineweb_tokenizer(
                    name=spec["tok_name"],
                    mode=spec["mode"],
                    vocab_size=spec["vocab_size"],
                    stage1_vocab_size=spec["stage1_vocab_size"],
                    data_root=data_root,
                )
            elif not suffix:
                tokenizer = GPT2BPETokenizer("gpt2")
            else:
                raise ValueError(f"Unsupported dataset variant: {name}")
        # Share raw parquet shards with base wikitext103 directory to avoid duplicate downloads.
        raw_dir = Path(data_root) / "wikitext103" / "raw"
        train_shards = [
            download_file(f"{WIKITEXT103_BASE_URL}/{f}", raw_dir / f)
            for f in WIKITEXT103_TRAIN_SHARDS
        ]
        val_shards = [
            download_file(f"{WIKITEXT103_BASE_URL}/{f}", raw_dir / f)
            for f in WIKITEXT103_VAL_SHARDS
        ]
        n_train, train_bytes = _encode_parquet_shards(train_shards, tokenizer, train_bin)
        n_val, val_bytes = _encode_parquet_shards(val_shards, tokenizer, val_bin)
        bytes_per_token = val_bytes / max(n_val, 1)
        _save_meta(
            meta_path,
            tokenizer,
            bytes_per_token,
            n_train,
            n_val,
            train_bytes=train_bytes,
            val_bytes=val_bytes,
        )
        print(
            f"Prepared {out_dir}: vocab_size={tokenizer.vocab_size:,}, "
            f"train={n_train:,} tokens, val={n_val:,} tokens, "
            f"bytes/token={bytes_per_token:.3f}"
        )
        return out_dir, tokenizer

    if name == "fineweb_edu" or name.startswith("fineweb_edu_"):
        if tokenizer is None:
            suffix = name[len("fineweb_edu_") :] if name.startswith("fineweb_edu_") else ""
            if suffix in CUSTOM_TOKENIZER_SPECS:
                spec = CUSTOM_TOKENIZER_SPECS[suffix]
                tokenizer = prepare_fineweb_tokenizer(
                    name=spec["tok_name"],
                    mode=spec["mode"],
                    vocab_size=spec["vocab_size"],
                    stage1_vocab_size=spec["stage1_vocab_size"],
                    data_root=data_root,
                )
            elif not suffix:
                tokenizer = GPT2BPETokenizer("gpt2")
            else:
                raise ValueError(f"Unsupported dataset variant: {name}")
        raw_dir = Path(data_root) / "fineweb_edu" / "raw"
        shards = [
            download_file(f"{FINEWEB_EDU_BASE_URL}/{f}", raw_dir / f)
            for f in FINEWEB_EDU_SHARDS
        ]
        n_train, n_val, val_bytes = _encode_parquet_split(
            shards, tokenizer, train_bin, val_bin, val_target_tokens=2_000_000
        )
        bytes_per_token = val_bytes / max(n_val, 1)
        _save_meta(meta_path, tokenizer, bytes_per_token, n_train, n_val, val_bytes=val_bytes)
        print(
            f"Prepared {out_dir}: vocab_size={tokenizer.vocab_size:,}, "
            f"train={n_train:,} tokens, val={n_val:,} tokens, "
            f"bytes/token={bytes_per_token:.3f}"
        )
        return out_dir, tokenizer

    raise ValueError(f"Unsupported dataset: {name}")


def _save_meta(
    meta_path: Path,
    tokenizer: Tokenizer,
    bytes_per_token: float,
    train_tokens: int,
    val_tokens: int,
    train_bytes: int | None = None,
    val_bytes: int | None = None,
) -> None:
    if isinstance(tokenizer, CharTokenizer):
        meta = {
            "tokenizer": "char",
            "vocab_size": tokenizer.vocab_size,
            "itos": tokenizer.itos,
            "stoi": tokenizer.stoi,
            "bytes_per_token": bytes_per_token,
            "train_tokens": train_tokens,
            "val_tokens": val_tokens,
        }
    elif isinstance(tokenizer, CustomBPETokenizer):
        tok_file = meta_path.parent / "tokenizer.json"
        tokenizer.save(tok_file)
        meta = {
            "tokenizer": "custom_bpe",
            "name": tokenizer.name,
            "mode": tokenizer.mode,
            "stage1_vocab_size": tokenizer.stage1_vocab_size,
            "tokenizer_file": tok_file.name,
            "vocab_size": tokenizer.vocab_size,
            "bytes_per_token": bytes_per_token,
            "train_tokens": train_tokens,
            "val_tokens": val_tokens,
        }
    else:
        meta = {
            "tokenizer": "bpe",
            "encoding_name": getattr(tokenizer, "encoding_name", "gpt2"),
            "vocab_size": tokenizer.vocab_size,
            "bytes_per_token": bytes_per_token,
            "train_tokens": train_tokens,
            "val_tokens": val_tokens,
        }
    if train_bytes is not None:
        meta["train_bytes"] = train_bytes
    if val_bytes is not None:
        meta["val_bytes"] = val_bytes
    with open(meta_path, "wb") as f:
        pickle.dump(meta, f)


def load_meta(meta_path: str | Path) -> dict:
    with open(meta_path, "rb") as f:
        return pickle.load(f)


def load_tokenizer_from_meta(meta_path: str | Path) -> Tokenizer:
    meta_path = Path(meta_path)
    meta = load_meta(meta_path)
    tok_type = meta.get("tokenizer")
    if tok_type == "custom_bpe":
        tok_file = meta_path.parent / meta.get("tokenizer_file", "tokenizer.json")
        return CustomBPETokenizer.load(tok_file)
    if tok_type == "bpe":
        return GPT2BPETokenizer(meta.get("encoding_name", "gpt2"))
    return CharTokenizer.load(meta_path)


class MemmapLoader:
    """Memory-mapped random-window batch loader with cached memmaps and pinned uint16 staging."""

    def __init__(
        self,
        data_dir: str | Path,
        block_size: int,
        batch_size: int,
        device: str,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.block_size = block_size
        self.batch_size = batch_size
        self.device = device
        self.device_type = "cuda" if "cuda" in device else "cpu"
        self.train_path = self.data_dir / "train.bin"
        self.val_path = self.data_dir / "val.bin"
        meta_path = self.data_dir / "meta.pkl"
        self.meta = load_meta(meta_path) if meta_path.exists() else {}
        self.bytes_per_token: float | None = self.meta.get("bytes_per_token")
        assert self.train_path.exists(), f"Missing {self.train_path}"
        assert self.val_path.exists(), f"Missing {self.val_path}"

        # Cache read-only memmaps once so get_batch avoids repeated mmap/munmap syscalls.
        self._memmaps = {
            "train": np.memmap(self.train_path, dtype=np.uint16, mode="r"),
            "val": np.memmap(self.val_path, dtype=np.uint16, mode="r"),
        }
        self._offsets = np.arange(self.block_size + 1, dtype=np.int64)[None, :]
        if self.device_type == "cuda":
            self._host_buf = torch.empty(
                (self.batch_size, self.block_size + 1),
                dtype=torch.uint16,
                pin_memory=True,
            )
            self._host_np = self._host_buf.numpy()
        else:
            self._host_buf = None
            self._host_np = None

    def get_batch(self, split: str) -> tuple[torch.Tensor, torch.Tensor]:
        data = self._memmaps[split]
        ix = torch.randint(len(data) - self.block_size, (self.batch_size,)).numpy()
        idx = ix[:, None] + self._offsets
        if self.device_type == "cuda":
            # Stage compact uint16 windows into pre-allocated pinned RAM (4x smaller PCIe transfer).
            np.take(data, idx, out=self._host_np)
            gpu_buf = self._host_buf.to(self.device, non_blocking=True).to(torch.int64)
            return gpu_buf[:, :-1].contiguous(), gpu_buf[:, 1:].contiguous()
        windows = torch.from_numpy(data[idx].astype(np.int64))
        return windows[:, :-1].contiguous(), windows[:, 1:].contiguous()


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare tokenized datasets for ai-playground.")
    parser.add_argument(
        "--dataset",
        default="shakespeare_char",
        choices=[
            "shakespeare_char",
            "shakespeare",
            "wikitext103",
            "wikitext103_bpe8k",
            "wikitext103_superbpe8k",
            "wikitext103_superbpe16k",
            "fineweb_edu",
            "fineweb_edu_bpe8k",
            "fineweb_edu_superbpe8k",
            "fineweb_edu_superbpe16k",
        ],
    )
    parser.add_argument("--data-root", default="data")
    args = parser.parse_args()
    prepare_dataset(name=args.dataset, data_root=args.data_root)


if __name__ == "__main__":
    main()
