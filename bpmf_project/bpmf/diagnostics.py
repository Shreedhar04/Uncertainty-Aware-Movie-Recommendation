"""Convergence diagnostics: split R-hat and effective sample size (Gelman et al., BDA3 / Stan)."""
from __future__ import annotations

import numpy as np

DIAG_KEYS = ("normU", "normV", "normLamU", "normLamV", "normMuU", "normMuV",
             "normb", "normc", "tau_b", "tau_c", "alpha")


def rhat(x):
    """Split R-hat for x of shape (n_chains, T)."""
    x = np.asarray(x, float)
    T = x.shape[1] // 2
    if T < 2:
        return np.nan
    s = np.concatenate([x[:, :T], x[:, T:2 * T]], axis=0)
    W = s.var(1, ddof=1).mean()
    if W <= 0:
        return np.nan
    B = T * s.mean(1).var(ddof=1)
    var_plus = (T - 1) / T * W + B / T
    return float(np.sqrt(var_plus / W))


def ess(x):
    """Bulk effective sample size for x of shape (n_chains, T) (Geyer initial positive sequence)."""
    x = np.asarray(x, float)
    C, T = x.shape
    if T < 4:
        return np.nan
    W = x.var(1, ddof=1).mean()
    if W <= 0:
        return np.nan
    B = T * x.mean(1).var(ddof=1) if C > 1 else 0.0
    var_plus = (T - 1) / T * W + B / T
    xc = x - x.mean(1, keepdims=True)
    f = np.fft.rfft(xc, n=2 * T, axis=1)
    acov = np.fft.irfft(f * np.conj(f), axis=1)[:, :T] / T
    acov *= T / (T - np.arange(T))                      # unbiased autocovariance
    rho = 1.0 - (W - acov.mean(0)) / var_plus
    rho[0] = 1.0
    tau, k = -1.0, 0
    prev = np.inf
    while 2 * k + 1 < T:
        pk = rho[2 * k] + rho[2 * k + 1]
        if pk < 0:
            break
        pk = min(pk, prev)                              # monotone sequence
        tau += 2 * pk
        prev = pk
        k += 1
    tau = max(tau, 1.0 / np.log10(max(C * T, 10)))
    return float(C * T / tau)


def chain_diagnostics(post, n_pairs=20, seed=0):
    """R-hat / ESS for the norms the paper monitors, hyper-precisions, alpha and random predictions."""
    out = {}
    C = post.n_chains
    for k in DIAG_KEYS:
        if k in post.trace and post.trace[k].shape[1] > post.retained[-1]:
            x = post.trace[k][:, post.retained]
            if np.ptp(x) > 0:
                out[k] = (rhat(x), ess(x))
    rng = np.random.default_rng(seed)
    pu = rng.integers(0, post.n_users, n_pairs)
    pi = rng.integers(0, post.n_items, n_pairs)
    ps = post.pair_samples(pu, pi).reshape(C, -1, n_pairs)
    r = [rhat(ps[:, :, j]) for j in range(n_pairs)]
    e = [ess(ps[:, :, j]) for j in range(n_pairs)]
    out["pred(max rhat / min ess)"] = (float(np.nanmax(r)), float(np.nanmin(e)))
    rh = [v[0] for v in out.values() if np.isfinite(v[0])]
    es = [v[1] for v in out.values() if np.isfinite(v[1])]
    return {"per_quantity": out,
            "max_rhat": float(max(rh)) if rh else float("nan"),
            "min_ess": float(min(es)) if es else float("nan")}
