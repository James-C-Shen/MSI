"""Evaluation metrics for dependency prediction."""

from __future__ import annotations

import torch


def compute_metrics(
    scores: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
) -> dict[str, float]:
    """Compute regression metrics over valid (non-padded) positions.

    Args:
        scores: ``(B, N)`` predicted dependency scores.
        labels: ``(B, N)`` ground-truth labels.
        mask: ``(B, N)`` boolean mask (True = valid IU).

    Returns:
        Dict with ``"mse"``, ``"mae"`` keys. Also ``"pearson_r"`` and
        ``"kendall_tau"`` when ``scipy`` is available.
    """
    mask_f = mask.float()
    total = mask_f.sum().clamp(min=1)

    # MSE
    se = ((scores - labels) ** 2) * mask_f
    mse = se.sum().item() / total.item()

    # MAE
    ae = (scores - labels).abs() * mask_f
    mae = ae.sum().item() / total.item()

    result: dict[str, float] = {"mse": mse, "mae": mae}

    # Flatten valid positions once, before optional scipy metrics
    s_flat = scores[mask].detach().cpu().numpy()
    l_flat = labels[mask].detach().cpu().numpy()
    if len(s_flat) < 2:
        return result

    # Pearson r (optional)
    try:
        from scipy.stats import pearsonr
        r, _ = pearsonr(s_flat, l_flat)
        result["pearson_r"] = float(r)
    except ImportError:
        pass

    # Kendall tau (optional)
    try:
        from scipy.stats import kendalltau
        tau, _ = kendalltau(s_flat, l_flat)
        result["kendall_tau"] = float(tau)
    except ImportError:
        pass

    return result
