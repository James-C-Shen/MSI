"""Evaluation metrics for dependency prediction.

Includes both regression metrics (MSE, MAE, Pearson r) and ranking metrics
(NDCG@k, MRR, Precision@k, Recall@k) since dependency prediction is
fundamentally a ranking problem: rank IUs by necessity for the given task.
"""

from __future__ import annotations

import torch


def compute_metrics(
    scores: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
) -> dict[str, float]:
    """Compute regression + ranking metrics over valid (non-padded) positions.

    Args:
        scores: ``(B, N)`` predicted dependency scores.
        labels: ``(B, N)`` ground-truth labels.
        mask: ``(B, N)`` boolean mask (True = valid IU).

    Returns:
        Dict with ``"mse"``, ``"mae"``, ``"ndcg@3"``, ``"mrr"``, etc.
    """
    mask_f = mask.float()
    total = mask_f.sum().clamp(min=1)

    # ---- Regression metrics ----
    se = ((scores - labels) ** 2) * mask_f
    mse = se.sum().item() / total.item()
    ae = (scores - labels).abs() * mask_f
    mae = ae.sum().item() / total.item()
    result: dict[str, float] = {"mse": mse, "mae": mae}

    # Flatten for correlation metrics
    s_flat = scores[mask].detach().cpu().numpy()
    l_flat = labels[mask].detach().cpu().numpy()
    if len(s_flat) >= 2:
        try:
            from scipy.stats import pearsonr
            r, _ = pearsonr(s_flat, l_flat)
            result["pearson_r"] = float(r)
        except ImportError:
            pass
        try:
            from scipy.stats import kendalltau
            tau, _ = kendalltau(s_flat, l_flat)
            result["kendall_tau"] = float(tau)
        except ImportError:
            pass

    # ---- Per-sample ranking metrics ----
    for k in (1, 3, 5):
        ndcg = _compute_ndcg(scores, labels, mask, k=k)
        result[f"ndcg@{k}"] = ndcg
    result["mrr"] = _compute_mrr(scores, labels, mask)

    return result


def _compute_ndcg(scores, labels, mask, k=3):
    """NDCG@k averaged over valid prompts."""
    ndcg_sum = 0.0
    count = 0
    for b in range(scores.size(0)):
        n = mask[b].sum().item()
        if n < 1:
            continue
        n = int(n)
        s = scores[b, :n]
        l = labels[b, :n]

        # Ideal DCG: sort by true labels descending
        ideal_rel, _ = l.sort(descending=True)
        dcg_ideal = _dcg(ideal_rel, k)

        # Predicted DCG: sort by predicted scores descending
        _, pred_order = s.sort(descending=True)
        pred_rel = l[pred_order]
        dcg_pred = _dcg(pred_rel, k)

        ndcg_sum += (dcg_pred / dcg_ideal) if dcg_ideal > 0 else 0.0
        count += 1
    return ndcg_sum / max(count, 1)


def _dcg(rel, k):
    """Discounted Cumulative Gain at k."""
    k = min(k, len(rel))
    gains = rel[:k] / torch.log2(torch.arange(2, k + 2, dtype=rel.dtype, device=rel.device))
    return gains.sum().item()


def _compute_mrr(scores, labels, mask):
    """Mean Reciprocal Rank: where is the most important IU predicted?"""
    mrr_sum = 0.0
    count = 0
    for b in range(scores.size(0)):
        n = mask[b].sum().item()
        if n < 1:
            continue
        n = int(n)
        s = scores[b, :n]
        l = labels[b, :n]

        # Which IU has the highest true dependency?
        best_idx = l.argmax().item()
        # Where does the model rank it?
        _, ranked = s.sort(descending=True)
        rank = (ranked == best_idx).nonzero(as_tuple=True)[0].item() + 1
        mrr_sum += 1.0 / rank
        count += 1
    return mrr_sum / max(count, 1)
