"""Dataset download, tokenization, and memmap batch loader."""

from __future__ import annotations

import argparse
import pickle
import urllib.request
from pathlib import Path

import numpy as np
import torch

from ai_playground.lib.tokenizers import CharTokenizer, GPT2BPETokenizer, Tokenizer

TINYSHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


def download_text(url: str, dest: Path) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"Downloading {url} -> {dest}")
        urllib.request.urlretrieve(url, dest)
    return dest.read_text(encoding="utf-8")


def prepare_dataset(
    name: str = "shakespeare_char",
    data_root: str | Path = "data",
    tokenizer: Tokenizer | None = None,
    train_ratio: float = 0.9,
) -> tuple[Path, Tokenizer]:
    """Prepare train.bin, val.bin, and meta.pkl for Karpathy's Shakespeare datasets."""
    out_dir = Path(data_root) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    train_bin = out_dir / "train.bin"
    val_bin = out_dir / "val.bin"
    meta_path = out_dir / "meta.pkl"

    if train_bin.exists() and val_bin.exists() and meta_path.exists():
        loaded_tok = load_tokenizer_from_meta(meta_path)
        return out_dir, loaded_tok

    if name not in {"shakespeare_char", "shakespeare"}:
        raise ValueError(f"Unsupported dataset: {name}")

    text = download_text(TINYSHAKESPEARE_URL, out_dir / "input.txt")
    print(f"Dataset '{name}' length: {len(text):,} characters")

    if tokenizer is None:
        if name == "shakespeare_char":
            tokenizer = CharTokenizer.from_text(text)
        else:
            tokenizer = GPT2BPETokenizer("gpt2")

    split_idx = int(len(text) * train_ratio)
    train_ids = np.array(tokenizer.encode(text[:split_idx]), dtype=np.uint16)
    val_ids = np.array(tokenizer.encode(text[split_idx:]), dtype=np.uint16)

    train_ids.tofile(train_bin)
    val_ids.tofile(val_bin)

    if isinstance(tokenizer, CharTokenizer):
        tokenizer.save(meta_path)
    else:
        meta = {
            "tokenizer": "bpe",
            "encoding_name": getattr(tokenizer, "encoding_name", "gpt2"),
            "vocab_size": tokenizer.vocab_size,
        }
        with open(meta_path, "wb") as f:
            pickle.dump(meta, f)

    print(
        f"Prepared {out_dir}: vocab_size={tokenizer.vocab_size:,}, "
        f"train={len(train_ids):,} tokens, val={len(val_ids):,} tokens"
    )
    return out_dir, tokenizer


def load_tokenizer_from_meta(meta_path: str | Path) -> Tokenizer:
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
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
        assert self.train_path.exists(), f"Missing {self.train_path}"
        assert self.val_path.exists(), f"Missing {self.val_path}"

    def get_batch(self, split: str) -> tuple[torch.Tensor, torch.Tensor]:
        path = self.train_path if split == "train" else self.val_path
        # Recreate memmap per batch to avoid numpy memmap memory buildup (per nanoGPT).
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
        choices=["shakespeare_char", "shakespeare"],
    )
    parser.add_argument("--data-root", default="data")
    args = parser.parse_args()
    prepare_dataset(name=args.dataset, data_root=args.data_root)


if __name__ == "__main__":
    main()
