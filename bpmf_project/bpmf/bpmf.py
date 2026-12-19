"""Bayesian PMF via Gibbs sampling, as in Salakhutdinov & Mnih (ICML 2008).

Follows the paper:
  * Likelihood Eq.1; Gaussian factor priors Eq.5-6; Gaussian-Wishart hyper-priors Eq.7-8
    with nu0 = D, W0 = I, mu0 = 0.
  * Factor conditionals Eq.11-13, sampled in parallel for all users / all items.
  * Hyper-parameter conditional Eq.14 (Normal-Wishart).
  * Observation precision alpha FIXED (paper: alpha = 2).
  * Sampler initialised at a MAP solution; prediction = average over retained samples (Eq.10);
    a sample is kept after every full Gibbs step (thin=1).

Implementation choices that are NOT stated in the paper (list them in your write-up):
  * Ratings are centred by the global mean (inherited from the original PMF setup; the model
    itself is zero-mean because mu0 = 0).
  * Eq.14 is implemented with the standard CENTRED scatter matrix (see README).
  * beta0 is unspecified in the paper; default 2.0.
  * MAP initialisation uses ridge ALS (lambda=als_lam), not the paper's SGD-trained PMF.
  * Sweep order is U, V, Theta_U, Theta_V, a rotation of the paper's cyclic order. Samples are
    stored after the full cycle, so each stored (U, V, Theta) is one coherent Gibbs state.
"""
from __future__ import annotations

import time

import numpy as np

from .als import fit_als, group_by
from .core import Posterior, run_chains, sample_factors, sample_hyper


def bpmf_chain(u, i, r, n_users, n_items, *, K=20, alpha=2.0, n_burn=150, n_samples=300,
               thin=1, beta0=2.0, als_lam=10.0, als_iters=10, init="als", val=None,
               seed=0, verbose=False, store_dtype=np.float32) -> Posterior:
    """One Gibbs chain. `val`=(u,i,r) is used only to monitor convergence, never for fitting."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    mu = float(np.mean(r))
    rc = r - mu

    if init == "als":
        m0 = fit_als(u, i, rc, n_users, n_items, k=K, lam=als_lam, iters=als_iters,
                     use_bias=False, mu=0.0, seed=seed)
        U, V = m0.P.copy(), m0.Q.copy()
    elif init == "random":
        U, V = rng.normal(0, .1, (n_users, K)), rng.normal(0, .1, (n_items, K))
    else:
        raise ValueError(f"init must be 'als' or 'random', got {init!r}")

    ou, pu = group_by(u, n_users)
    oi, pi = group_by(i, n_items)
    iu, ru = i[ou], rc[ou]
    ui, ri = u[oi], rc[oi]
    nu0, W0inv = float(K), np.eye(K)

    muU, LamU = sample_hyper(U, beta0, nu0, W0inv, rng)
    muV, LamV = sample_hyper(V, beta0, nu0, W0inv, rng)

    S = n_samples
    Us = np.empty((S, n_users, K), store_dtype)
    Vs = np.empty((S, n_items, K), store_dtype)
    muUs, LamUs = np.empty((S, K)), np.empty((S, K, K))
    keys = ("normU", "normV", "normLamU", "normLamV", "normMuU", "normMuV", "val_rmse_single")
    tr = {k: [] for k in keys}
    vr_avg, vsum, stored, retained = [], None, 0, []
    n_iter = n_burn + S * thin

    for t in range(n_iter):
        U = sample_factors(V, pu, iu, ru, muU, LamU, alpha, rng)          # Eq. 11-13
        V = sample_factors(U, pi, ui, ri, muV, LamV, alpha, rng)
        muU, LamU = sample_hyper(U, beta0, nu0, W0inv, rng)               # Eq. 14
        muV, LamV = sample_hyper(V, beta0, nu0, W0inv, rng)
        tr["normU"].append(np.linalg.norm(U)); tr["normV"].append(np.linalg.norm(V))
        tr["normLamU"].append(np.linalg.norm(LamU)); tr["normLamV"].append(np.linalg.norm(LamV))
        tr["normMuU"].append(np.linalg.norm(muU)); tr["normMuV"].append(np.linalg.norm(muV))
        p = None
        if val is not None:
            vu, vi, vr = val
            p = np.einsum("nk,nk->n", U[vu], V[vi]) + mu
            tr["val_rmse_single"].append(float(np.sqrt(np.mean((np.clip(p, 1, 5) - vr) ** 2))))
        else:
            tr["val_rmse_single"].append(np.nan)
        if t >= n_burn and (t - n_burn + 1) % thin == 0:
            Us[stored], Vs[stored], muUs[stored], LamUs[stored] = U, V, muU, LamU
            stored += 1
            retained.append(t)
            if p is not None:
                vsum = p if vsum is None else vsum + p
                vr_avg.append(float(np.sqrt(np.mean((np.clip(vsum / stored, 1, 5) - vr) ** 2))))
        if verbose and (t + 1) % max(1, n_iter // 10) == 0:
            msg = f"  [bpmf seed={seed}] sweep {t+1}/{n_iter}"
            if val is not None:
                msg += f"  val RMSE single {tr['val_rmse_single'][-1]:.4f}"
                if vr_avg:
                    msg += f"  avg {vr_avg[-1]:.4f}"
            print(msg + f"  [{time.perf_counter()-t0:.0f}s]", flush=True)

    trace = {k: np.asarray(v) for k, v in tr.items()}
    trace["val_rmse_avg"] = np.asarray(vr_avg) if vr_avg else np.full(S, np.nan)
    return Posterior(mu=mu, U=Us, V=Vs, muU=muUs, LamU=LamUs, alpha=np.full(S, float(alpha)),
                     retained=np.asarray(retained), trace=trace,
                     meta={"fit_seconds": time.perf_counter() - t0})


def fit_bpmf(u, i, r, n_users, n_items, *, n_chains=1, n_jobs=1, seed=0, **kw) -> Posterior:
    """Run `n_chains` independent paper-faithful chains and pool the retained samples."""
    return run_chains(bpmf_chain, (u, i, r, n_users, n_items), n_chains, seed, n_jobs, **kw)
