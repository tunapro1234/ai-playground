"""Autoregressive text generation from saved checkpoints."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import torch

from ai_playground.data import load_tokenizer_from_meta
from ai_playground.models import GPT, GPTConfig, ModernGPT, ModernGPTConfig
from ai_playground.train import default_device, default_dtype


def generate_samples(
    ckpt_path: str | Path,
    prompt: str = "\n",
    num_samples: int = 1,
    max_new_tokens: int = 500,
    temperature: float = 0.8,
    top_k: int = 200,
    seed: int = 1337,
    device: str | None = None,
    data_root: str | Path = "data",
) -> list[str]:
    device = device or default_device()
    dtype = default_dtype(device)
    device_type = "cuda" if "cuda" in device else "cpu"

    torch.manual_seed(seed)
    if device_type == "cuda":
        torch.cuda.manual_seed(seed)

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_args = dict(checkpoint["model_args"])
    if model_args.get("model_type") == "modern_gpt":
        model = ModernGPT(ModernGPTConfig(**model_args), verbose=False)
    else:
        model = GPT(GPTConfig(**model_args), verbose=False)
    state_dict = checkpoint["model"]
    for k in list(state_dict.keys()):
        if k.startswith("_orig_mod."):
            state_dict[k[len("_orig_mod.") :]] = state_dict.pop(k)
    model.load_state_dict(state_dict)
    model.eval()
    model.to(device)

    dataset = checkpoint.get("train_config", {}).get("dataset", "shakespeare_char")
    meta_path = Path(data_root) / dataset / "meta.pkl"
    tokenizer = load_tokenizer_from_meta(meta_path)

    start_ids = tokenizer.encode(prompt)
    x = torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...]

    ptdtype = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }[dtype]
    ctx = (
        nullcontext()
        if device_type == "cpu"
        else torch.amp.autocast(device_type=device_type, dtype=ptdtype)
    )

    outputs: list[str] = []
    with torch.no_grad():
        with ctx:
            for _ in range(num_samples):
                y = model.generate(x, max_new_tokens, temperature=temperature, top_k=top_k)
                outputs.append(tokenizer.decode(y[0].tolist()))
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample text from a ai-playground checkpoint.")
    parser.add_argument("--ckpt", default="runs/nanogpt_shakespeare_char/ckpt.pt")
    parser.add_argument("--prompt", default="\n")
    parser.add_argument("--num-samples", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=400)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    samples = generate_samples(
        ckpt_path=args.ckpt,
        prompt=args.prompt,
        num_samples=args.num_samples,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        seed=args.seed,
    )
    for text in samples:
        print(text)
        print("-" * 40)


if __name__ == "__main__":
    main()
