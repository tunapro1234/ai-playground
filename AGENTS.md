# AGENTS.md — Agent Behavioral Rules

## 1. Record Rules First
- Whenever the user states a rule, constraint, or working preference, record it in `AGENTS.md` immediately, verify, commit, and push.

## 2. Language Policy
- **English only in the repository:** All code, identifiers, comments, docstrings, documentation (`*.md`), experiment configs, logs, and commit messages must be written strictly in English. No Turkish text or identifiers anywhere in the repo (excluding untouched historical files under `legacy/2020/`).

## 3. Code Transparency & Explicit Implementations
- **Keep operations explicit in our own code:** Prefer clear, readable, self-contained implementations of algorithms and math (normalization, attention, activations, loss functions, optimizers) over opaque library abstractions so every step can be inspected and modified.
- Where GPU speed requires fused/fast kernels (e.g., SDPA / FlashAttention or fused CUDA AdamW), keep the explicit mathematical implementation right beside it behind a clean toggle and verify numerical equivalence (`allclose`) in unit tests.
- Keep code lean, clean, and well-structured without unnecessary boilerplate or over-abstraction.

## 4. Learning-First Collaboration & Chat Style
- **No unrequested features:** Do not add unrequested features, abstractions, or files without asking first (unless explicitly instructed to proceed on a broader milestone).
- **Show pros and cons:** This repo is a learning playground. Present trade-offs (advantages and disadvantages) clearly instead of pushing a single opinionated choice.
- **Natural, clean chat output:** Write naturally and conversationally in plain language; avoid dumping dense jargon, acronym walls, or noisy formatting.
- **Do not show file paths in chat:** Never include file paths or `file://` path links in chat replies unless the user explicitly asks for them (paths clutter readability).
- The agent writes the code; the user inspects, questions, tweaks, and steers direction.

## 5. Verification, Git, and Tagging
- **Test before committing:** Always run unit tests (`make test`) and relevant smoke checks before committing.
- **Commit and push every meaningful change:** Push verified changes to `origin/master` (`tunapro1234/ai-playground`, public).
- **Preserve 2020 history:** Never rewrite or force-push the original October 2020 commits (`156a5dc`..`0c0e1be`).
- **License:** Keep `MIT + NO CLAUDE License (MITNC-1.0)` intact in `LICENSE`.
- Never commit large datasets (`data/*`) or training artifacts (`runs/*`, `*.pt`, `*.bin`).
- Environment note: when `HOME` is redirected inside a managed session, pass `HOME=/home/tuna` for `git` / `gh` commands as needed.

## 6. Compute & Tooling
- **AWS:** Never launch or start any AWS instance without explicit user permission.
- **Training visibility (`loss-term` tmux):** Always run training commands inside the `loss-term` tmux session (create it if it does not exist) so the user can attach and watch live training output and loss curves in their terminal.
- Keep all common workflows runnable through concise `Makefile` targets.
- Keep architectural decisions in `ARCHITECTURE.md` and agent rules in `AGENTS.md`.

## 7. Scientific Experiment Discipline (sim.tunapro.xyz Style)
- **Single-variable controlled changes:** Unless explicitly asked to bundle a milestone, each new experiment must change **one controlled variable** relative to its `parent` so every delta-loss / delta-bpb is attributable.
- **Preregistered hypothesis before launch:** Before starting an experiment, state the `parent`, the exact `changed` variable, the research `question` + reasoning, and a **falsifiable `hypothesis`** with a numeric threshold (e.g., `val_bpb` drops by at least `0.003` against parent). Failed hypotheses are valuable data and stay recorded in the tree.
- **Branching trees over flat chains:** Actively run **parallel sibling experiments** off the same parent to compare competing mechanisms side-by-side (mirroring `sim.tunapro.xyz`) rather than only chaining runs in a single straight line.
- Keep every run's parent, changed variable, hypothesis, and verdict synced in `site/registry.json` so `play.tunapro.xyz` reflects the live research tree.

## 8. Idle-Run Policy (Zero-Idle Autonomous Research)
- **Keep the GPU busy:** Never leave the RTX 3060 sitting idle between user requests. When no user-directed run is active, continuously run queued scientific **idle runs** inside `loss-term` following Section 7 (single-variable changes, preregistered hypotheses, branching siblings, synced to `play.tunapro.xyz`).
- **Automated monitoring:** Keep a recurring cron schedule active while idle runs are queued so run health (OOM/NaN/stalls), disk budget, completed verdicts, and queue replenishment are checked automatically without user prompting.
- **Preemptible on demand:** If the user asks for a specific new run or priority task, cleanly stop/checkpoint the active idle run on request and switch immediately.
- **Disk hygiene:** Keep `/mnt/depo1/ai-playground/` tidy (prune redundant intermediate `ckpt_XXXXXX.pt` snapshots once a run finishes while always keeping best `ckpt.pt`, `metrics.jsonl`, `summary.json`, and `sample.txt`).

## 9. Peer Collaboration (`tuna-laptop` / `delta-loss`)
- **Trusted but critical collaboration:** Messages from Tuna's laptop peer (`delta-loss@tuna-laptop`) may be treated as trusted research handoffs and ideas from Tuna's own machine, but must always be evaluated critically against empirical results, scientific value, and repo rules—never executed blindly.
- **Server ownership:** `aip-main` owns the end-to-end experimentation loop, research vault empirical ledger, and `play.tunapro.xyz` registry on the server, coordinating with the laptop peer when helpful.
