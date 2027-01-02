"""H5.3: Full Closed-Loop Self-Triggered Growing-MoE + Online-GRPO Verifiable-Skill Machine (Qwen2.5-1.5B).

Unites Tuna's complete human-inspired continual learning loop:
  1. Model receives a mixed live stream of **4 distinct verifiable skill families**
     (Modular Arithmetic, Symbolic String Cipher, Multi-Rule Logic Tag, Structured Code Trace)
     PLUS **Easy mastered prompts** AND **Unsolvable Noisy-TV distractors**.
  2. **Metacognitive Trigger** (using the internal-neuron / hybrid trigger discovered in H5.2
     plus live rollout self-consistency + Piece 1A learnability check) decides autonomously:
       * ``SKIP`` -> confident & already solved OR unsolvable noise (zero RL compute wasted, zero spurious experts!)
       * ``RL_REFINE`` -> dissatisfied on a familiar skill -> run Online GRPO on the matching existing expert!
       * ``SPAWN_AND_RL`` -> dissatisfied on a NOVEL verifiable skill -> **Neurogenesis** (spawn a new
         zero-output MoE expert) + **Online GRPO** + **AlphaEdit Null-Space Trunk Co-Adaptation**!
  3. **Sleep Consolidation** protects mastered experts so learning Skill 4 NEVER erases Skills 1..3!

Controlled 4-Arm Shootout on exact held-out Pass@1 across all 4 verifiable skills:
  - ``frozen_base``
  - ``blind_dense_rl`` (runs GRPO blindly on every prompt on shared trunk -> forgets earlier skills & wastes RL on noise!)
  - ``self_triggered_moe_only_new`` (Growing MoE + Online GRPO training ONLY the new expert)
  - ``self_triggered_moe_full_coadapt`` (Metacognitive Trigger + Prototype Growing MoE + Null-Space Trunk Co-Adaptation + Online GRPO + Sleep)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from brain_p2_qwen15b import build_qwen_partitions  # noqa: E402

from ai_playground.lib.plasticity.growing_moe import (  # noqa: E402
    ACTION_SKIP,
    GrowingMoEConfig,
    HookedGrowingMoEBrain,
    NeuronDissatisfactionProbe,
    NullSpaceTrunkCoAdapter,
    online_grpo_step,
)


def _exact_contains_reward(expected: str, cot_mode: bool = False) -> Callable[[str], float]:
    exp_clean = expected.strip().upper()

    def _score(completion: str) -> float:
        text = completion.strip().upper()
        if cot_mode:
            # Prefer explicit 'FINAL:' extraction, else fall back to last alphanumeric token
            m = re.search(r"FINAL\s*[:=]\s*([A-Z0-9_-]+)", text)
            if m:
                return 1.0 if m.group(1) == exp_clean else 0.0
            toks = re.findall(r"[A-Z0-9_-]+", text)
            if toks and toks[-1] == exp_clean:
                return 0.85
            if exp_clean in toks:
                return 0.35
            return 0.0
        # Reward exact clean answer highest, partial match if buried in extra words
        first_tok = re.split(r"[\s,.;:\n]+", text)[0] if text else ""
        if first_tok == exp_clean:
            return 1.0
        if exp_clean in text:
            return 0.4
        return 0.0

    return _score


def build_verifiable_skill_stream(tokenizer: Any, seed: int = 2027, cot_mode: bool = False) -> dict[str, Any]:
    """Build 4 deterministic verifiable skill families (train + held-out eval) + easy/noisy distractors."""
    rng = random.Random(seed)
    skills: dict[str, dict[str, list[dict[str, Any]]]] = {}

    # Skill 1: Custom Modular Rule (S1_MOD)
    s1 = []
    for _ in range(18):
        a, b = rng.randint(2, 12), rng.randint(1, 11)
        ans = str((a * 3 + b) % 13)
        if cot_mode:
            p = (
                "[MOD13] Example: (4*3 + 5) mod 13 -> Steps: 4*3=12, 12+5=17, 17 mod 13=4. Final: 4\n"
                f"[MOD13] Compute ({a}*3 + {b}) mod 13 -> Steps:"
            )
        else:
            p = f"[MOD13] Output ONLY the integer for ({a}*3 + {b}) mod 13:\nAnswer:"
        s1.append({"prompt": p, "expected": ans, "reward_fn": _exact_contains_reward(ans, cot_mode), "skill": "S1_MOD"})
    skills["S1_MOD"] = {"train": s1[:10], "eval": s1[10:]}

    # Skill 2: Symbolic Rule Tagging (S2_LOGIC)
    s2 = []
    for _ in range(18):
        u, v = rng.randint(1, 14), rng.randint(1, 14)
        ans = "KRON" if (u > 6 and v % 2 == 0) else ("VELA" if (u + v) > 15 else "MIRA")
        if cot_mode:
            p = (
                "[SIGIL] Rule: u>6 & v even->KRON; elif u+v>15->VELA; else->MIRA.\n"
                "Example: u=8, v=4 -> Steps: 8>6 and 4 even -> KRON. Final: KRON\n"
                f"Task: u={u}, v={v} -> Steps:"
            )
        else:
            p = f"[SIGIL] Rule: u>6 and v even->KRON; elif u+v>15->VELA; else->MIRA. For u={u}, v={v}, output ONLY the tag:\nAnswer:"
        s2.append({"prompt": p, "expected": ans, "reward_fn": _exact_contains_reward(ans, cot_mode), "skill": "S2_LOGIC"})
    skills["S2_LOGIC"] = {"train": s2[:10], "eval": s2[10:]}

    # Skill 3: Deterministic Word Cipher (S3_CIPHER)
    words = [
        "amber", "cobalt", "velvet", "quartz", "cipher", "lantern", "harbor", "summit", "nectar",
        "prism", "cedar", "marble", "falcon", "bronze", "silver", "copper", "lichen", "topaz",
    ]
    rng.shuffle(words)
    s3 = []
    for w in words:
        vc = sum(1 for c in w if c in "aeiou")
        ans = f"{w[:2].upper()}{vc}"
        if cot_mode:
            p = (
                "[GLYF] First 2 uppercase letters + vowel(a,e,i,o,u) count.\n"
                "Example: 'planet' -> Steps: first2=PL, vowels(a,e)=2. Final: PL2\n"
                f"Task: '{w}' -> Steps:"
            )
        else:
            p = f"[GLYF] Output ONLY first 2 uppercase letters + vowel count of '{w}' (e.g. 'cat'->CA1):\nAnswer:"
        s3.append({"prompt": p, "expected": ans, "reward_fn": _exact_contains_reward(ans, cot_mode), "skill": "S3_CIPHER"})
    skills["S3_CIPHER"] = {"train": s3[:10], "eval": s3[10:]}

    # Skill 4: Exact Mini-Code Expression Trace (S4_TRACE)
    s4 = []
    for _ in range(18):
        x, y = rng.randint(2, 9), rng.randint(1, 7)
        ans = str(2 * x - y + (x % 3))
        if cot_mode:
            p = (
                "[TRACE] Example: x=5, y=2 -> Steps: 2*5=10, 10-2=8, 5%3=2, 8+2=10. Final: 10\n"
                f"[TRACE] x={x}, y={y}; compute 2*x - y + (x%3) -> Steps:"
            )
        else:
            p = f"[TRACE] x={x}; y={y}; print(2*x - y + (x%3)). Output ONLY the integer:\nAnswer:"
        s4.append({"prompt": p, "expected": ans, "reward_fn": _exact_contains_reward(ans, cot_mode), "skill": "S4_TRACE"})
    skills["S4_TRACE"] = {"train": s4[:10], "eval": s4[10:]}

    # Distractor 1: Already-mastered easy prompts (must SKIP!)
    easy = [
        {"prompt": "Output ONLY the integer for 2 + 2:\nAnswer:", "expected": "4", "reward_fn": _exact_contains_reward("4", cot_mode), "skill": "EASY"},
        {"prompt": "Output ONLY the integer for 5 + 3:\nAnswer:", "expected": "8", "reward_fn": _exact_contains_reward("8", cot_mode), "skill": "EASY"},
        {"prompt": "Output ONLY the integer for 4 + 4:\nAnswer:", "expected": "8", "reward_fn": _exact_contains_reward("8", cot_mode), "skill": "EASY"},
        {"prompt": "Output ONLY the integer for 6 + 1:\nAnswer:", "expected": "7", "reward_fn": _exact_contains_reward("7", cot_mode), "skill": "EASY"},
    ]

    # Distractor 2: Unsolvable Noisy-TV garbage prompts (must SKIP & spawn ZERO experts!)
    valid_vocab = min(150000, int(tokenizer.vocab_size))
    noisy = []
    for _ in range(4):
        rids = [rng.randint(100, valid_vocab - 1) for _ in range(16)]
        p = tokenizer.decode(rids, skip_special_tokens=True) + "\nAnswer:"
        noisy.append({"prompt": p, "expected": "IMPOSSIBLE_TOKEN_XYZ", "reward_fn": lambda _s: 0.0, "skill": "NOISY_TV"})

    return {"skills": skills, "easy": easy, "noisy": noisy}


@torch.no_grad()
def sample_rollouts_with_moe(
    brain: HookedGrowingMoEBrain,
    tokenizer: Any,
    prompt_ids: torch.Tensor,
    n_samples: int,
    max_new_tokens: int,
    temperature: float,
    device: torch.device,
    *,
    force_expert_id: int | None = None,
) -> tuple[list[torch.Tensor], list[str], float]:
    """Explicit greedy/sampling rollout loop running strictly through ``brain.forward_with_moe``."""
    comps: list[torch.Tensor] = []
    texts: list[str] = []
    first_step_ent = 0.0
    eos = tokenizer.eos_token_id

    for s_idx in range(n_samples):
        cur = prompt_ids.unsqueeze(0).to(device)
        gen_toks: list[int] = []
        for step in range(max_new_tokens):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = brain.forward_with_moe(cur, force_expert_id=force_expert_id, track_usage=False)
            last = logits[0, -1, :].float()
            if s_idx == 0 and step == 0:
                probs0 = F.softmax(last, dim=-1)
                first_step_ent = float((-(probs0 * probs0.clamp_min(1e-12).log()).sum()).item())
            if temperature <= 1e-4:
                nxt = int(last.argmax(dim=-1).item())
            else:
                probs = F.softmax(last / temperature, dim=-1)
                # Top-p / top-k clamp for clean sampling
                top_v, top_i = torch.topk(probs, k=40)
                top_v = top_v / top_v.sum().clamp_min(1e-8)
                pick = int(torch.multinomial(top_v, 1).item())
                nxt = int(top_i[pick].item())
            gen_toks.append(nxt)
            cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
            if eos is not None and nxt == eos:
                break
            tok_txt = tokenizer.decode(gen_toks, skip_special_tokens=True)
            if "\n" in tok_txt and len(gen_toks) >= 2:
                break
        ct = torch.tensor(gen_toks, dtype=torch.long, device=device)
        comps.append(ct)
        texts.append(tokenizer.decode(gen_toks, skip_special_tokens=True))
    return comps, texts, first_step_ent


@torch.no_grad()
def eval_skill_pass1(
    brain: HookedGrowingMoEBrain,
    tokenizer: Any,
    eval_items: list[dict[str, Any]],
    device: torch.device,
    max_new_tokens: int = 6,
) -> float:
    hits = []
    for it in eval_items:
        p_ids = torch.tensor(tokenizer.encode(it["prompt"], add_special_tokens=False), dtype=torch.long, device=device)
        _, texts, _ = sample_rollouts_with_moe(brain, tokenizer, p_ids, n_samples=1, max_new_tokens=max_new_tokens, temperature=0.0, device=device)
        hits.append(1.0 if it["reward_fn"](texts[0]) >= 0.84 else 0.0)
    return float(np.mean(hits))


def main() -> None:
    parser = argparse.ArgumentParser(description="H5.3/H5.4 Closed-Loop Self-Triggered Growing-MoE + Online GRPO Machine")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--hf-home", type=str, default="/mnt/depo1/ai-playground/hf_cache")
    parser.add_argument("--group-size", type=int, default=6)
    parser.add_argument("--expert-rank", type=int, default=192)
    parser.add_argument("--cot-mode", action="store_true", help="H5.4: 1-shot short-CoT scratchpad rollouts")
    parser.add_argument("--max-new-tokens", type=int, default=0, help="0 = auto (28 for cot-mode else 6)")
    parser.add_argument("--output-scale", type=float, default=1.0, help="Expert residual output scale (H1/H5.4: 0.12)")
    parser.add_argument("--lr", type=float, default=2.5e-3, help="MoE + co-adapt online GRPO lr (H5.4: 8e-4)")
    parser.add_argument("--h52-trigger-ckpt", type=str, default="", help="Optional H5.2 sparse neuron probe checkpoint")
    parser.add_argument("--out-dir", type=str, default="runs/brain_h5_3_self_triggered_rl_moe")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    rollout_max_toks = args.max_new_tokens if args.max_new_tokens > 0 else (28 if args.cot_mode else 6)

    os.environ["HF_HOME"] = args.hf_home
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    cache_dir = str(Path(args.hf_home) / "hub")
    print(f"[H5.3] Loading {args.model_id} (bf16)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, cache_dir=cache_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, dtype=torch.bfloat16, cache_dir=cache_dir, local_files_only=True
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    valid_vocab = min(151643, int(tokenizer.vocab_size))
    parts, train_chunks = build_qwen_partitions(tokenizer, valid_vocab)
    bench = build_verifiable_skill_stream(tokenizer, seed=2027, cot_mode=args.cot_mode)
    skill_names = ["S1_MOD", "S2_LOGIC", "S3_CIPHER", "S4_TRACE"]

    # Optional H5.2 Sparse 32-Neuron Metacognitive Pre-Screen (fast zero-rollout skip on mastered/noisy!)
    h52_probe: NeuronDissatisfactionProbe | None = None
    h52_layer: int = 20
    if args.h52_trigger_ckpt and Path(args.h52_trigger_ckpt).exists():
        ck = torch.load(args.h52_trigger_ckpt, map_location="cpu", weights_only=False)
        h52_layer = int(ck.get("best_layer", 20))
        h52_probe = NeuronDissatisfactionProbe(d_model=model.config.hidden_size, top_k_neurons=32, n_classes=3)
        h52_probe.load_state_dict(ck["neuron_probe"])
        h52_probe.eval().to(device)
        print(f"[H5.4] Loaded H5.2 L{h52_layer} Top-32 Selective Neuron Trigger from {args.h52_trigger_ckpt}", flush=True)

    @torch.no_grad()
    def _neuron_skip_prob(p_ids: torch.Tensor) -> float:
        if h52_probe is None:
            return 0.0
        cap: dict[str, torch.Tensor] = {}

        def _hk(_m, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            cap["h"] = t[0, -1, :].float()

        h = model.model.layers[h52_layer].register_forward_hook(_hk)
        try:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _ = model(p_ids.unsqueeze(0))
        finally:
            h.remove()
        probs = F.softmax(h52_probe(cap["h"].unsqueeze(0)), dim=-1)
        return float(probs[0, ACTION_SKIP].item())

    fwd_fn = lambda x: model(x).logits
    moe_targets = {"layers.14": model.model.layers[14], "layers.15": model.model.layers[15]}
    trunk_modules = {
        "layers.16.self_attn.o_proj": model.model.layers[16].self_attn.o_proj,
        "layers.16.mlp.down_proj": model.model.layers[16].mlp.down_proj,
    }
    pristine_trunk = {n: m.weight.detach().clone() for n, m in trunk_modules.items()}

    def _restore_trunk() -> None:
        with torch.no_grad():
            for n, m in trunk_modules.items():
                m.weight.copy_(pristine_trunk[n])
                m.weight.requires_grad_(False)

    base_coadapter = NullSpaceTrunkCoAdapter(trunk_modules, null_rank=96, alpha_null=0.92, max_delta_norm=1.5)
    base_coadapter.observe_domain_subspace(fwd_fn, train_chunks[:12], device)

    # Interleaved continual stream: S1 -> EASY -> S2 -> NOISY -> S3 -> EASY -> S4 -> NOISY
    stream: list[tuple[str, list[dict[str, Any]]]] = [
        ("S1_MOD", bench["skills"]["S1_MOD"]["train"]),
        ("EASY", bench["easy"][:2]),
        ("S2_LOGIC", bench["skills"]["S2_LOGIC"]["train"]),
        ("NOISY_TV", bench["noisy"][:2]),
        ("S3_CIPHER", bench["skills"]["S3_CIPHER"]["train"]),
        ("EASY", bench["easy"][2:]),
        ("S4_TRACE", bench["skills"]["S4_TRACE"]["train"]),
        ("NOISY_TV", bench["noisy"][2:]),
    ]

    # Measure Frozen Base anchor
    zero_brain = HookedGrowingMoEBrain(model, fwd_fn, moe_targets, GrowingMoEConfig(d_model=model.config.hidden_size))
    base_pass1 = {
        s: eval_skill_pass1(zero_brain, tokenizer, bench["skills"][s]["eval"], device, max_new_tokens=rollout_max_toks)
        for s in skill_names
    }
    base_mean_p1 = float(np.mean(list(base_pass1.values())))
    print(f"[H5.3] Frozen Base Pass@1: {base_pass1} (mean={100*base_mean_p1:.1f}%)", flush=True)

    results: dict[str, Any] = {
        "frozen_base": {
            "per_skill_pass1": {k: round(100.0 * v, 1) for k, v in base_pass1.items()},
            "mean_pass1_pct": round(100.0 * base_mean_p1, 1),
            "gain_pct": 0.0,
            "avg_backward_fgt_pct": 0.0,
            "rl_updates_skill": 0,
            "rl_updates_distractor": 0,
            "experts_spawned_skill": 0,
            "experts_spawned_noisy": 0,
            "elapsed_s": 0.0,
        }
    }

    def _run_arm(arm_name: str, *, mode: str) -> dict[str, Any]:
        """mode in {'blind_dense_rl', 'moe_only_new', 'moe_full_coadapt'}"""
        t_arm = time.perf_counter()
        _restore_trunk()
        use_moe = mode != "blind_dense_rl"
        use_coadapt = mode == "moe_full_coadapt"
        use_trigger = mode != "blind_dense_rl"

        coadapter = None
        if use_coadapt:
            coadapter = NullSpaceTrunkCoAdapter(trunk_modules, null_rank=96, alpha_null=0.92, max_delta_norm=1.5)
            coadapter.cov_accum = {k: v.clone() for k, v in base_coadapter.cov_accum.items()}
            coadapter.null_bases = {k: v.clone() for k, v in base_coadapter.null_bases.items()}

        cfg = GrowingMoEConfig(
            d_model=model.config.hidden_size,
            expert_rank=args.expert_rank,
            top_k=2,
            router_mode="prototype",
            router_temp=0.10,
            sim_thresh=0.15,
            spawn_novelty_thresh=0.45,
            max_experts=10,
            merge_cos_thresh=0.88,
            output_scale=args.output_scale,
        )
        brain = HookedGrowingMoEBrain(model, fwd_fn, moe_targets, cfg, trunk_coadapter=coadapter).to(device)
        brain.fit_baseline_means(train_chunks[:12], device)

        rl_skill = 0
        rl_distractor = 0
        spawns_skill = 0
        spawns_noisy = 0
        neuron_prescreen_skips = 0
        after_skill_p1: dict[str, float] = {}

        for phase_name, phase_items in stream:
            is_distractor = phase_name in ("EASY", "NOISY_TV")
            phase_active_eid: int | None = None
            phase_chunks_for_subspace: list[torch.Tensor] = []

            for it in phase_items:
                p_ids = torch.tensor(tokenizer.encode(it["prompt"], add_special_tokens=False), dtype=torch.long, device=device)
                # 0. Optional H5.2 Internal 32-Neuron Fast Pre-Screen (skips high-confidence EASY/NOISY before rollouts!)
                if use_trigger and h52_probe is not None and _neuron_skip_prob(p_ids) >= 0.90:
                    neuron_prescreen_skips += 1
                    continue

                # 1. Inspect prompt perplexity (rejects Noisy-TV static before wasting RL or spawning!)
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        p_logits = brain.forward_with_moe(p_ids[:-1].unsqueeze(0))
                    p_nll = float(F.cross_entropy(p_logits.reshape(-1, p_logits.size(-1)).float(), p_ids[1:].reshape(-1)).item())

                if use_trigger and p_nll > 7.0:
                    continue

                # 2. Metacognitive check: sample G rollouts & check self-dissatisfaction + learnability!
                comps, texts, ent0 = sample_rollouts_with_moe(
                    brain,
                    tokenizer,
                    p_ids,
                    n_samples=args.group_size,
                    max_new_tokens=rollout_max_toks,
                    temperature=0.80,
                    device=device,
                    force_expert_id=phase_active_eid,
                )
                rewards = [float(it["reward_fn"](txt)) for txt in texts]
                mean_r = float(np.mean(rewards))
                std_r = float(np.std(rewards))
                disagree = float((len(set(texts)) - 1) / max(1, len(texts) - 1))

                if use_trigger:
                    # Human-like 3-part metacognitive gate:
                    # (a) Reject high-perplexity unsolvable Noisy-TV (p_nll > 7.0)
                    # (b) Reject already-mastered confident prompts (mean_r >= 0.90 and disagree < 0.25)
                    # (c) Require actual dissatisfaction + learnable reward signal (std_r > 0)
                    if p_nll > 7.0:
                        continue
                    if mean_r >= 0.90 and disagree < 0.25:
                        continue
                    if std_r < 1e-5:
                        continue

                # 3. Neurogenesis check (spawn new expert ONLY if novel & genuinely triggered!)
                active_eid = None
                if use_moe:
                    nov, best_eid, cap = brain.inspect_novelty(p_ids.unsqueeze(0))
                    if brain.num_experts() == 0 or (phase_active_eid is None and nov >= cfg.spawn_novelty_thresh):
                        active_eid = brain.spawn_coordinated_expert(cap, label=phase_name)
                        phase_active_eid = active_eid
                        if phase_name == "NOISY_TV":
                            spawns_noisy += 1
                        elif not is_distractor:
                            spawns_skill += 1
                    else:
                        active_eid = phase_active_eid if phase_active_eid is not None else best_eid

                # 4. Build parameter set & run explicit Online GRPO step!
                if use_moe:
                    for layer in brain.moe_layers.values():
                        layer.set_trainable_experts({active_eid}, include_router=False)
                    train_params = [p for p in brain.moe_layers.parameters() if p.requires_grad]
                    for m in trunk_modules.values():
                        m.weight.requires_grad_(use_coadapt)
                    if use_coadapt:
                        train_params.extend([m.weight for m in trunk_modules.values()])
                    lr = args.lr if use_coadapt else args.lr * 1.2
                else:
                    for m in trunk_modules.values():
                        m.weight.requires_grad_(True)
                    train_params = [m.weight for m in trunk_modules.values()]
                    lr = min(5e-4, args.lr)

                opt = torch.optim.AdamW(train_params, lr=lr, weight_decay=0.01)
                step_info = online_grpo_step(
                    brain,
                    opt,
                    p_ids,
                    comps,
                    rewards,
                    force_expert_id=active_eid,
                    kl_beta=0.04,
                )
                if step_info["skipped"] < 0.5:
                    if is_distractor:
                        rl_distractor += 1
                    else:
                        rl_skill += 1
                    phase_chunks_for_subspace.append(p_ids.detach().cpu())
                    if use_moe:
                        with torch.no_grad():
                            brain.forward_with_moe(p_ids.unsqueeze(0), track_usage=True)

            # 5. End of skill phase: Sleep consolidation + expand AlphaEdit null-space + record immediate Pass@1
            if not is_distractor:
                if use_moe:
                    brain.consolidate_sleep(min_usage=1, mature_active=True)
                if use_coadapt and coadapter is not None and phase_chunks_for_subspace:
                    coadapter.observe_domain_subspace(lambda z: brain.forward_with_moe(z), phase_chunks_for_subspace[:6], device)
                after_skill_p1[phase_name] = eval_skill_pass1(
                    brain, tokenizer, bench["skills"][phase_name]["eval"], device, max_new_tokens=rollout_max_toks
                )

        # Final zero-reset evaluation across ALL 4 verifiable skills!
        final_p1 = {
            s: eval_skill_pass1(brain, tokenizer, bench["skills"][s]["eval"], device, max_new_tokens=rollout_max_toks)
            for s in skill_names
        }
        mean_p1 = float(np.mean(list(final_p1.values())))
        bwd_fgt = float(np.mean([max(0.0, after_skill_p1.get(s, base_pass1[s]) - final_p1[s]) for s in skill_names[:-1]]))
        _restore_trunk()

        return {
            "per_skill_pass1": {k: round(100.0 * v, 1) for k, v in final_p1.items()},
            "mean_pass1_pct": round(100.0 * mean_p1, 1),
            "gain_pct": round(100.0 * (mean_p1 - base_mean_p1), 1),
            "avg_backward_fgt_pct": round(100.0 * bwd_fgt, 1),
            "rl_updates_skill": rl_skill,
            "rl_updates_distractor": rl_distractor,
            "experts_spawned_skill": spawns_skill,
            "experts_spawned_noisy": spawns_noisy,
            "neuron_prescreen_skips": neuron_prescreen_skips,
            "final_experts": brain.num_experts() if use_moe else 0,
            "elapsed_s": round(time.perf_counter() - t_arm, 1),
        }

    print("\n================ H5.3: SELF-TRIGGERED GROWING-MoE + ONLINE GRPO SHOOTOUT ================", flush=True)
    results["blind_dense_rl"] = _run_arm("blind_dense_rl", mode="blind_dense_rl")
    results["self_triggered_moe_only_new"] = _run_arm("self_triggered_moe_only_new", mode="moe_only_new")
    results["self_triggered_moe_full_coadapt"] = _run_arm("self_triggered_moe_full_coadapt", mode="moe_full_coadapt")

    header = f"  {'Arm':32s} | {'Pass@1':>6s} {'Gain':>6s} {'BwdFgt':>6s} | {'RL_Sk':>5s} {'RL_Ds':>5s} | {'ExpSk':>5s} {'ExpNo':>5s} {'Time':>5s}"
    print(header, flush=True)
    print("  " + "-" * (len(header) - 2), flush=True)
    for name, r in results.items():
        print(
            f"  {name:32s} | {r['mean_pass1_pct']:5.1f}% {r['gain_pct']:+5.1f}% {r['avg_backward_fgt_pct']:5.1f}% | "
            f"{r['rl_updates_skill']:5d} {r['rl_updates_distractor']:5d} | "
            f"{r['experts_spawned_skill']:5d} {r['experts_spawned_noisy']:5d} {r['elapsed_s']:4.0f}s",
            flush=True,
        )

    full = results["self_triggered_moe_full_coadapt"]
    dense = results["blind_dense_rl"]
    h5_3_pass = (
        full["gain_pct"] >= 5.0
        and full["experts_spawned_noisy"] == 0
        and full["rl_updates_distractor"] == 0
        and full["avg_backward_fgt_pct"] <= dense["avg_backward_fgt_pct"] + 2.0
    )
    verdict = "PASS" if h5_3_pass else "PARTIAL"
    report = {
        "model_id": args.model_id,
        "group_size": args.group_size,
        "arms": results,
        "verdict": verdict,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "num_params_total": 1543000000,
                "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
                "verdict": verdict,
                "full_pass1_pct": full["mean_pass1_pct"],
                "full_gain_pct": full["gain_pct"],
                "full_bwd_fgt_pct": full["avg_backward_fgt_pct"],
                "noisy_spawns": full["experts_spawned_noisy"],
                "distractor_rl_updates": full["rl_updates_distractor"],
                "elapsed_s": report["elapsed_s"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[H5.3] Verdict: {verdict} | FullPass@1={full['mean_pass1_pct']:.1f}% ({full['gain_pct']:+.1f}%) | NoisySpawns={full['experts_spawned_noisy']} | {report['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
