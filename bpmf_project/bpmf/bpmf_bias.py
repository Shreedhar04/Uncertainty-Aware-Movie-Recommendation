"""BPMF with sampled user / item biases (EXTENSION - not in the paper).

Model:   r_ui = mu + b_u + c_i + U_u . V_i + eps,   eps ~ N(0, 1/alpha)
         b_u ~ N(0, 1/tau_b),  c_i ~ N(0, 1/tau_c),   tau_b, tau_c ~ Gamma(a0, b0)
         (U_u, V_i, hyper-parameters exactly as in the paper)
         optional: alpha ~ Gamma(a_alpha, b_alpha) when learn_alpha=True (paper keeps alpha = 2).

Inference is exact blocked Gibbs. Each user's (b_u, U_u) is drawn JOINTLY from its Gaussian
conditional by augmenting the item features to [1, V_i] and the prior to
blockdiag(tau_b, Lambda_U); items are symmetric. This reuses `sample_factors` unchanged and mixes
better than drawing biases and factors separately. Then tau_b, tau_c, (alpha), Theta_U, Theta_V.

Biases are sampled, so their uncertainty (large for rarely rated users/items) propagates into
the predictive distribution - unlike a fixed item-mean offset.
"""
from __future__ import annotations

import time

import numpy as np

from .als import fit_als, group_by
from .core import (Posterior, augmented_prior, run_chains, sample_factors, sample_hyper)


def bpmf_bias_chain(u, i, r, n_users, n_items, *, K=20, alpha=2.0, learn_alpha=False,
                    alpha_prior=(1e-2, 1e-2), tau_prior=(1e-2, 1e-2), n_burn=150, n_samples=300,
                    thin=1, beta0=2.0, als_lam=10.0, als_iters=10, init="als", val=None, seed=0,
                    verbose=False, store_dtype=np.float32) -> Posterior:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    mu = float(np.mean(r))
    n_obs = len(r)

    if init == "als":
        m0 = fit_als(u, i, r, n_users, n_items, k=K, lam=als_lam, iters=als_iters,
                     use_bias=True, mu=mu, seed=seed)
        U, V, b, c = m0.P.copy(), m0.Q.copy(), m0.bu.copy(), m0.bi.copy()
    elif init == "random":
        U, V = rng.normal(0, .1, (n_users, K)), rng.normal(0, .1, (n_items, K))
        b, c = np.zeros(n_users), np.zeros(n_items)
    else:
        raise ValueError(f"init must be 'als' or 'random', got {init!r}")

    ou, pu = group_by(u, n_users)
    oi, pi = group_by(i, n_items)
    iu, ui = i[ou], u[oi]
    nu0, W0inv = float(K), np.eye(K)
    a_t, b_t = tau_prior
    tau_b = 1.0 / max(float(np.mean(b ** 2)), 1e-2)
    tau_c = 1.0 / max(float(np.mean(c ** 2)), 1e-2)

    muU, LamU = sample_hyper(U, beta0, nu0, W0inv, rng)
    muV, LamV = sample_hyper(V, beta0, nu0, W0inv, rng)

    S = n_samples
    Us = np.empty((S, n_users, K), store_dtype); Vs = np.empty((S, n_items, K), store_dtype)
    bs, cs = np.empty((S, n_users), store_dtype), np.empty((S, n_items), store_dtype)
    muUs, LamUs = np.empty((S, K)), np.empty((S, K, K))
    al_s, tb_s, tc_s = np.empty(S), np.empty(S), np.empty(S)
    keys = ("normU", "normV", "normLamU", "normLamV", "normMuU", "normMuV",
            "normb", "normc", "tau_b", "tau_c", "alpha", "val_rmse_single")
    tr = {k: [] for k in keys}
    vr_avg, vsum, stored, retained = [], None, 0, []
    n_iter = n_burn + S * thin

    for t in range(n_iter):
        # block 1: (b_u, U_u) | V, c, hyper  -- features [1, V_i], target r - mu - c_i
        mU, PU = augmented_prior(tau_b, LamU, muU)
        out = sample_factors(np.hstack([np.ones((n_items, 1)), V]), pu, iu,
                             (r - mu - c[i])[ou], mU, PU, alpha, rng)
        b, U = out[:, 0], out[:, 1:]
        # block 2: (c_i, V_i) | U, b, hyper   -- features [1, U_u], target r - mu - b_u
        mV, PV = augmented_prior(tau_c, LamV, muV)
        out = sample_factors(np.hstack([np.ones((n_users, 1)), U]), pi, ui,
                             (r - mu - b[u])[oi], mV, PV, alpha, rng)
        c, V = out[:, 0], out[:, 1:]
        # variance parameters (conjugate Gamma updates, rate parametrisation)
        tau_b = rng.gamma(a_t + 0.5 * n_users, 1.0 / (b_t + 0.5 * float(b @ b)))
        tau_c = rng.gamma(a_t + 0.5 * n_items, 1.0 / (b_t + 0.5 * float(c @ c)))
        if learn_alpha:
            resid = r - mu - b[u] - c[i] - np.einsum("nk,nk->n", U[u], V[i])
            alpha = rng.gamma(alpha_prior[0] + 0.5 * n_obs,
                              1.0 / (alpha_prior[1] + 0.5 * float(resid @ resid)))
        muU, LamU = sample_hyper(U, beta0, nu0, W0inv, rng)
        muV, LamV = sample_hyper(V, beta0, nu0, W0inv, rng)

        for k, v in (("normU", np.linalg.norm(U)), ("normV", np.linalg.norm(V)),
                     ("normLamU", np.linalg.norm(LamU)), ("normLamV", np.linalg.norm(LamV)),
                     ("normMuU", np.linalg.norm(muU)), ("normMuV", np.linalg.norm(muV)),
                     ("normb", np.linalg.norm(b)), ("normc", np.linalg.norm(c)),
                     ("tau_b", tau_b), ("tau_c", tau_c), ("alpha", alpha)):
            tr[k].append(float(v))
        p = None
        if val is not None:
            vu, vi, vr = val
            p = np.einsum("nk,nk->n", U[vu], V[vi]) + mu + b[vu] + c[vi]
            tr["val_rmse_single"].append(float(np.sqrt(np.mean((np.clip(p, 1, 5) - vr) ** 2))))
        else:
            tr["val_rmse_single"].append(np.nan)
        if t >= n_burn and (t - n_burn + 1) % thin == 0:
            Us[stored], Vs[stored], bs[stored], cs[stored] = U, V, b, c
            muUs[stored], LamUs[stored] = muU, LamU
            al_s[stored], tb_s[stored], tc_s[stored] = alpha, tau_b, tau_c
            stored += 1
            retained.append(t)
            if p is not None:
                vsum = p if vsum is None else vsum + p
                vr_avg.append(float(np.sqrt(np.mean((np.clip(vsum / stored, 1, 5) - vr) ** 2))))
        if verbose and (t + 1) % max(1, n_iter // 10) == 0:
            msg = f"  [bpmf-bias seed={seed}] sweep {t+1}/{n_iter}  alpha {alpha:.3f}"
            if val is not None:
                msg += f"  val RMSE single {tr['val_rmse_single'][-1]:.4f}"
                if vr_avg:
                    msg += f"  avg {vr_avg[-1]:.4f}"
            print(msg + f"  [{time.perf_counter()-t0:.0f}s]", flush=True)

    trace = {k: np.asarray(v) for k, v in tr.items()}
    trace["val_rmse_avg"] = np.asarray(vr_avg) if vr_avg else np.full(S, np.nan)
    return Posterior(mu=mu, U=Us, V=Vs, muU=muUs, LamU=LamUs, alpha=al_s, b=bs, c=cs,
                     tau_b=tb_s, tau_c=tc_s, retained=np.asarray(retained), trace=trace,
                     meta={"fit_seconds": time.perf_counter() - t0})


def fit_bpmf_bias(u, i, r, n_users, n_items, *, n_chains=1, n_jobs=1, seed=0, **kw) -> Posterior:
    return run_chains(bpmf_bias_chain, (u, i, r, n_users, n_items), n_chains, seed, n_jobs, **kw)
