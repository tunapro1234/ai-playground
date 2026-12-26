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

from ai_playground.lib.tokenizers import CharTokenizer, GPT2BPETokenizer, Tokenizer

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


def download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"Downloading {url} -> {dest}")
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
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

    with open(out_bin, "wb") as fout:
        for path in shard_paths:
            pf = pq.ParquetFile(path)
            pbar = tqdm(total=pf.metadata.num_rows, desc=f"Tokenizing {path.name}", unit="rows")
            for batch in pf.iter_batches(batch_size=4096, columns=[text_column]):
                rows = batch.column(0).to_pylist()
                chunk = "".join(r for r in rows if r)
                if chunk:
                    total_bytes += len(chunk.encode("utf-8"))
                    ids = tokenizer.encode(chunk)
                    buf.extend(ids)
                    total_tokens += len(ids)
                    if len(buf) >= flush_threshold:
                        np.asarray(buf, dtype=np.uint16).tofile(fout)
                        buf.clear()
                pbar.update(len(rows))
            pbar.close()
        if buf:
            np.asarray(buf, dtype=np.uint16).tofile(fout)
            buf.clear()

    return total_tokens, total_bytes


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

    if name == "wikitext103":
        if tokenizer is None:
            tokenizer = GPT2BPETokenizer("gpt2")
        raw_dir = out_dir / "raw"
        train_shards = [
            download_file(f"{WIKITEXT103_BASE_URL}/{f}", raw_dir / f)
            for f in WIKITEXT103_TRAIN_SHARDS
        ]
        val_shards = [
            download_file(f"{WIKITEXT103_BASE_URL}/{f}", raw_dir / f)
            for f in WIKITEXT103_VAL_SHARDS
        ]
        n_train, _ = _encode_parquet_shards(train_shards, tokenizer, train_bin)
        n_val, val_bytes = _encode_parquet_shards(val_shards, tokenizer, val_bin)
        bytes_per_token = val_bytes / max(n_val, 1)
        _save_meta(meta_path, tokenizer, bytes_per_token, n_train, n_val)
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
    else:
        meta = {
            "tokenizer": "bpe",
            "encoding_name": getattr(tokenizer, "encoding_name", "gpt2"),
            "vocab_size": tokenizer.vocab_size,
            "bytes_per_token": bytes_per_token,
            "train_tokens": train_tokens,
            "val_tokens": val_tokens,
        }
    with open(meta_path, "wb") as f:
        pickle.dump(meta, f)


def load_meta(meta_path: str | Path) -> dict:
    with open(meta_path, "rb") as f:
        return pickle.load(f)


def load_tokenizer_from_meta(meta_path: str | Path) -> Tokenizer:
    meta = load_meta(meta_path)
    if meta.get("tokenizer") == "bpe":
        return GPT2BPETokenizer(meta.get("encoding_name", "gpt2"))
    return CharTokenizer.load(meta_path)


class MemmapLoader:
    """Memory-mapped random-window batch loader matching nanoGPT's get_batch."""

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

    def get_batch(self, split: str) -> tuple[torch.Tensor, torch.Tensor]:
        path = self.train_path if split == "train" else self.val_path
        data = np.memmap(path, dtype=np.uint16, mode="r")
        ix = torch.randint(len(data) - self.block_size, (self.batch_size,))
        x = torch.stack(
            [torch.from_numpy((data[i : i + self.block_size]).astype(np.int64)) for i in ix]
        )
        y = torch.stack(
            [torch.from_numpy((data[i + 1 : i + 1 + self.block_size]).astype(np.int64)) for i in ix]
        )
        if self.device_type == "cuda":
            x = x.pin_memory().to(self.device, non_blocking=True)
            y = y.pin_memory().to(self.device, non_blocking=True)
        else:
            x = x.to(self.device)
            y = y.to(self.device)
        return x, y


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare tokenized datasets for ai-playground.")
    parser.add_argument(
        "--dataset",
        default="shakespeare_char",
        choices=["shakespeare_char", "shakespeare", "wikitext103"],
    )
    parser.add_argument("--data-root", default="data")
    args = parser.parse_args()
    prepare_dataset(name=args.dataset, data_root=args.data_root)


if __name__ == "__main__":
    main()
