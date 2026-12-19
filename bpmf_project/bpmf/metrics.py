"""Rating, ranking and uncertainty metrics."""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


# ----- rating accuracy ------------------------------------------------------
def rmse(pred, true, lo=1.0, hi=5.0):
    return float(np.sqrt(np.mean((np.clip(pred, lo, hi) - true) ** 2)))


def mae(pred, true, lo=1.0, hi=5.0):
    return float(np.mean(np.abs(np.clip(pred, lo, hi) - true)))


# ----- top-K ranking --------------------------------------------------------
def ranking_metrics(scores, relevant, seen, ks=(5, 10)):
    """Precision@K, NDCG@K (binary gain, log2 discount) and Hit@K (share of users with >= 1 hit).

    scores   : (n, M) score of every item for each evaluated user
    relevant : list of n int arrays - relevant held-out items of each user
    seen     : list of n int arrays - items excluded from the candidate list (train/val items)
    Users with no relevant item are skipped (reported in n_skipped).
    """
    scores = np.array(scores, dtype=np.float64, copy=True)
    n, M = scores.shape
    kmax = min(max(ks), M)
    for row, s in enumerate(seen):
        scores[row, s] = -np.inf
    top = np.argpartition(-scores, kmax - 1, axis=1)[:, :kmax]
    order = np.argsort(-np.take_along_axis(scores, top, 1), axis=1)
    top = np.take_along_axis(top, order, 1)
    disc = 1.0 / np.log2(np.arange(2, kmax + 2))
    res = {f"{m}@{k}": [] for k in ks for m in ("precision", "ndcg", "hit")}
    used = 0
    for row in range(n):
        rel = relevant[row]
        if len(rel) == 0:
            continue
        used += 1
        hit = np.isin(top[row], rel).astype(float)
        for k in ks:
            kk = min(k, kmax)
            res[f"precision@{k}"].append(hit[:kk].sum() / k)
            res[f"hit@{k}"].append(float(hit[:kk].any()))   # 1 if >=1 relevant item in top-k
            idcg = disc[:min(kk, len(rel))].sum()
            res[f"ndcg@{k}"].append((hit[:kk] * disc[:kk]).sum() / idcg)
    out = {k: float(np.mean(v)) if v else float("nan") for k, v in res.items()}
    out["n_users"], out["n_skipped"] = used, n - used
    return out


# ----- uncertainty ----------------------------------------------------------
def interval_coverage(y, lo, hi):
    return float(np.mean((y >= lo) & (y <= hi)))


def mixture_nll(y, mean_samples, alpha_samples, chunk=5000):
    """Mean negative log predictive density of y under (1/S) sum_s N(y | m_s, 1/alpha_s)."""
    S, n = mean_samples.shape
    a = np.asarray(alpha_samples)[:, None]
    out = np.empty(n)
    for s0 in range(0, n, chunk):
        m = mean_samples[:, s0:s0 + chunk]
        ll = 0.5 * np.log(a / (2 * np.pi)) - 0.5 * a * (y[s0:s0 + chunk][None, :] - m) ** 2
        out[s0:s0 + chunk] = logsumexp(ll, axis=0) - np.log(S)
    return float(-out.mean())


def error_by_std(y, mean, std, bins=4):
    """RMSE inside quantile bins of predictive std (should increase with std if calibrated)."""
    edges = np.quantile(std, np.linspace(0, 1, bins + 1))
    b = np.clip(np.searchsorted(edges, std, side="right") - 1, 0, bins - 1)
    return [float(np.sqrt(np.mean((np.clip(mean[b == j], 1, 5) - y[b == j]) ** 2))) if (b == j).any()
            else float("nan") for j in range(bins)]
