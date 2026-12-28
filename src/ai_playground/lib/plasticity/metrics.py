"""Explicit mathematical metrics and diagnostics for brain-like plasticity experiments.

Every metric is implemented transparently in pure PyTorch (float32) with no external
ML dependencies (no scikit-learn), covering:
- Roy-Vetterli spectral effective rank (eRank) & top-1 singular energy ratio
- Smooth differentiable participation ratio (PR) for rank-collapse regularization
- Pairwise off-diagonal cosine similarity (anisotropy monitor)
- Exact Mann-Whitney U / ROC-AUC (with tie handling) and FPR@TPR
"""

from __future__ import annotations

import math

import torch


@torch.no_grad()
def effective_rank_matrix(mat: torch.Tensor, eps: float = 1e-12) -> tuple[float, float, float, float]:
    """Compute spectral diagnostics of a 2D matrix ``mat`` in float32.

    Uses the smaller Gram matrix (``mat @ mat.T`` or ``mat.T @ mat``) so a
    ``(512, 2048)`` fast-weight matrix takes <0.25 ms on GPU.

    Returns:
        ``(erank, top1_energy_ratio, spectral_norm, frobenius_norm)`` where:
        - ``erank`` is Roy-Vetterli effective rank ``exp(-sum(p_i log p_i))`` on singular values.
        - ``top1_energy_ratio`` is ``sigma_1^2 / sum(sigma_i^2)`` (Silent Rank Collapse alarm).
        - ``spectral_norm`` is ``sigma_1``.
        - ``frobenius_norm`` is ``||mat||_F``.
    """
    x = mat.detach().float()
    frob = float(torch.linalg.norm(x).item())
    if frob < eps:
        return 0.0, 0.0, 0.0, 0.0

    m, n = x.shape
    xd = x.double()
    gram = (xd @ xd.T) if m <= n else (xd.T @ xd)
    # Symmetrize numerically before eigvalsh in float64 to avoid sqrt(fp32_roundoff) inflation
    gram = 0.5 * (gram + gram.T)
    eigvals = torch.linalg.eigvalsh(gram)
    max_eig = eigvals.max().clamp_min(eps)
    eigvals = torch.where(eigvals > max_eig * 1e-12, eigvals, torch.zeros_like(eigvals))
    s = torch.sqrt(eigvals)
    s_sum = s.sum()
    if s_sum <= eps:
        return 0.0, 0.0, 0.0, frob

    p = s / s_sum
    p_pos = p[p > 1e-12]
    entropy = -(p_pos * torch.log(p_pos)).sum()
    erank = float(torch.exp(entropy).item())

    energy_total = eigvals.sum().clamp_min(eps)
    top1_energy = float((eigvals.max() / energy_total).item())
    spectral_norm = float(s.max().item())
    return erank, top1_energy, spectral_norm, frob


@torch.no_grad()
def activation_geometry(h: torch.Tensor, max_tokens: int = 2048, eps: float = 1e-8) -> dict[str, float]:
    """Measure hidden-state representation geometry to detect 4-mode latent collapse.

    Args:
        h: Hidden tensor of shape ``(..., d)``.
        max_tokens: Cap tokens sampled deterministically for pairwise cosine computation.

    Returns:
        Dict with ``norm_mean``, ``norm_std``, ``erank``, ``participation_ratio``,
        ``mean_cos``, and ``top1_energy_ratio``.
    """
    x = h.detach().float().reshape(-1, h.shape[-1])
    norms = torch.linalg.norm(x, dim=-1)
    norm_mean = float(norms.mean().item())
    norm_std = float(norms.std(unbiased=False).item())

    # Center activations across tokens before spectral analysis
    xc = x - x.mean(dim=0, keepdim=True)
    erank, top1_energy, _, _ = effective_rank_matrix(xc)
    pr = float(participation_ratio(x, center=True, eps=eps).item())

    # Deterministic strided subsample for pairwise cosine similarity
    n = x.shape[0]
    if n > max_tokens:
        idx = torch.linspace(0, n - 1, max_tokens, device=x.device).long()
        xs = x[idx]
    else:
        xs = x
    xn = xs / (torch.linalg.norm(xs, dim=-1, keepdim=True) + eps)
    # Off-diagonal mean cosine = (||sum_i u_i||^2 - N) / (N * (N - 1)) in O(N * d)!
    m = xn.shape[0]
    if m > 1:
        sum_vec = xn.sum(dim=0)
        mean_cos = float(((sum_vec.dot(sum_vec) - m) / (m * (m - 1))).item())
    else:
        mean_cos = 0.0

    return {
        "norm_mean": norm_mean,
        "norm_std": norm_std,
        "erank": erank,
        "participation_ratio": pr,
        "mean_cos": mean_cos,
        "top1_energy_ratio": top1_energy,
    }


def participation_ratio(h: torch.Tensor, center: bool = True, eps: float = 1e-8) -> torch.Tensor:
    """Differentiable Participation Ratio ``(tr G)^2 / tr(G^2)`` in ``[1, d]``.

    Unlike SVD backward (which can NaN on repeated singular values), Participation Ratio
    uses only Gram matrix traces and has smooth ``C^inf`` gradients everywhere.
    """
    x = h.float().reshape(-1, h.shape[-1])
    if center:
        x = x - x.mean(dim=0, keepdim=True)
    # Unit-RMS normalize to decouple rank from activation scale
    rms = torch.sqrt((x * x).mean() + eps)
    x = x / rms
    n = max(1, x.shape[0])
    gram = (x.T @ x) / float(n)
    tr_g = torch.trace(gram)
    tr_g2 = (gram * gram).sum()
    return (tr_g * tr_g) / (tr_g2 + eps)


def auroc_score(labels: torch.Tensor | list[int], scores: torch.Tensor | list[float]) -> float:
    """Exact ROC-AUC via Mann-Whitney U rank statistic with proper average tie ranks."""
    y = torch.as_tensor(labels, dtype=torch.long).reshape(-1)
    s = torch.as_tensor(scores, dtype=torch.float64).reshape(-1)
    assert y.numel() == s.numel(), "labels and scores must have identical length"
    n_pos = int((y == 1).sum().item())
    n_neg = int((y == 0).sum().item())
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = torch.argsort(s, stable=True)
    s_sorted = s[order]
    y_sorted = y[order]

    # Compute 1-based average ranks for ties
    n = s_sorted.numel()
    ranks = torch.empty(n, dtype=torch.float64)
    i = 0
    s_list = s_sorted.tolist()
    while i < n:
        j = i + 1
        while j < n and s_list[j] == s_list[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[i:j] = avg_rank
        i = j

    pos_rank_sum = ranks[y_sorted == 1].sum().item()
    auc = (pos_rank_sum - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg)
    return float(auc)


def fpr_at_tpr(
    pos_scores: torch.Tensor | list[float],
    neg_scores: torch.Tensor | list[float],
    target_tpr: float = 0.90,
) -> float:
    """False positive rate on ``neg_scores`` at the threshold achieving ``target_tpr`` on ``pos_scores``."""
    pos = torch.as_tensor(pos_scores, dtype=torch.float64).reshape(-1)
    neg = torch.as_tensor(neg_scores, dtype=torch.float64).reshape(-1)
    if pos.numel() == 0 or neg.numel() == 0:
        return float("nan")
    q = max(0.0, min(1.0, 1.0 - target_tpr))
    thresh = torch.quantile(pos, q).item()
    return float((neg >= thresh).float().mean().item())


def pure_ce_and_z(logits: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-token pure float32 CE loss, Shannon entropy, and ``log_z^2``.

    Returns:
        ``(nll, entropy, log_z_sq)`` each of shape matching ``targets``.
    """
    z = logits.float()
    log_z = torch.logsumexp(z, dim=-1)
    log_probs = z - log_z.unsqueeze(-1)
    probs = torch.exp(log_probs)
    entropy = -(probs * log_probs).sum(dim=-1)
    nll = -log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    log_z_sq = log_z * log_z
    return nll, entropy, log_z_sq


def safe_ratio(num: float, den: float, eps: float = 1e-8) -> float:
    if math.isnan(num) or math.isnan(den):
        return float("nan")
    return float(num / (abs(den) + eps))
