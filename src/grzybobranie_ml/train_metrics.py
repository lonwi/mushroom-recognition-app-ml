"""Classification, calibration and energy metrics on logits (numpy, float64)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, logsumexp


def confusion(labels: np.ndarray, preds: np.ndarray, k: int) -> np.ndarray:
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (labels, preds), 1)
    return cm


def classification_metrics(
    logits: np.ndarray, labels: np.ndarray, k: int
) -> dict[str, Any]:
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    n = int(labels.shape[0])
    if n == 0:
        return {"n": 0}
    preds = logits.argmax(1)
    top5 = np.argsort(-logits, axis=1)[:, : min(5, k)]
    cm = confusion(labels, preds, k)
    support = cm.sum(1)
    predicted = cm.sum(0)
    tp = np.diag(cm).astype(np.float64)
    recall = np.divide(tp, support, out=np.zeros(k), where=support > 0)
    precision = np.divide(tp, predicted, out=np.zeros(k), where=predicted > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros(k), where=denom > 0)
    present = support > 0
    return {
        "n": n,
        "top1": float((preds == labels).mean()),
        "top5": float((top5 == labels[:, None]).any(1).mean()),
        "macro_f1": float(f1[present].mean()) if present.any() else 0.0,
        "macro_recall": float(recall[present].mean()) if present.any() else 0.0,
        "per_class": {
            "support": support.tolist(),
            "recall": recall.tolist(),
            "precision": precision.tolist(),
            "f1": f1.tolist(),
        },
        "confusion": cm.tolist(),
    }


def nll(logits: np.ndarray, labels: np.ndarray, t: float) -> float:
    lp = log_softmax(np.asarray(logits, dtype=np.float64) / t, axis=1)
    return float(-lp[np.arange(len(labels)), labels].mean())


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Temperature minimising val NLL (bounded scalar search over log T in [-3, 3])."""
    res = minimize_scalar(
        lambda lt: nll(logits, labels, float(np.exp(lt))),
        bounds=(-3.0, 3.0),
        method="bounded",
        options={"xatol": 1e-6},
    )
    return float(np.exp(res.x))


def ece(
    logits: np.ndarray, labels: np.ndarray, t: float = 1.0, bins: int = 15
) -> dict[str, float]:
    """Expected / maximum calibration error, equal-width bins on top-1 confidence."""
    lp = log_softmax(np.asarray(logits, dtype=np.float64) / t, axis=1)
    conf = np.exp(lp.max(1))
    correct = (lp.argmax(1) == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, bins - 1)
    e, m = 0.0, 0.0
    for b in range(bins):
        sel = idx == b
        if not sel.any():
            continue
        gap = abs(correct[sel].mean() - conf[sel].mean())
        e += sel.mean() * gap
        m = max(m, gap)
    return {"ece": float(e), "mce": float(m)}


def ece_bootstrap_ci(
    logits: np.ndarray,
    labels: np.ndarray,
    t: float,
    bins: int = 15,
    n_boot: int = 1000,
    seed: int = 0,
) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(labels)
    vals = [
        ece(logits[i], labels[i], t, bins)["ece"]
        for i in (rng.integers(0, n, n) for _ in range(n_boot))
    ]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def energy(logits: np.ndarray, t: float) -> np.ndarray:
    """``E(x) = -T * logsumexp(z / T)`` per row (lower = more in-distribution)."""
    return -t * logsumexp(np.asarray(logits, dtype=np.float64) / t, axis=1)


def describe(
    values: np.ndarray, pcts: Sequence[float] = (1, 5, 25, 50, 75, 95, 99)
) -> dict[str, Any]:
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return {"n": 0}
    out: dict[str, Any] = {
        "n": int(v.size),
        "mean": float(v.mean()),
        "std": float(v.std()),
    }
    out.update({f"p{int(p)}": float(np.percentile(v, p)) for p in pcts})
    return out


def energy_stats(logits: np.ndarray, labels: np.ndarray, t: float) -> dict[str, Any]:
    e = energy(logits, t)
    correct = np.asarray(logits).argmax(1) == labels
    p_top1 = np.exp(
        log_softmax(np.asarray(logits, dtype=np.float64) / t, axis=1).max(1)
    )
    return {
        "temperature": t,
        "all": describe(e),
        "correct": describe(e[correct]),
        "incorrect": describe(e[~correct]),
        "p_top1": describe(p_top1),
    }
