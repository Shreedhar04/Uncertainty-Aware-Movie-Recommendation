"""Shared building blocks for the BPMF samplers and the posterior container.

Contents
--------
* ``sample_wishart`` / ``sample_hyper``  : Normal-Wishart hyper-parameter draw (paper Eq. 14).
* ``sample_factors``                     : conditional factor draw for every entity (Eq. 11-13).
* ``Posterior``                          : stored Gibbs samples + prediction / fold-in utilities (Eq. 10).
* ``run_chains``                         : run several independent chains (optionally in parallel).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np


# --------------------------------------------------------------------------- #
# Samplers
# --------------------------------------------------------------------------- #
def sample_wishart(W, nu, rng):
    """Bartlett decomposition: Lambda ~ Wishart(scale=W, dof=nu), mean nu*W."""
    K = W.shape[0]
    L = np.linalg.cholesky(W)
    A = np.zeros((K, K))
    A[np.diag_indices(K)] = np.sqrt(rng.chisquare(nu - np.arange(K)))
    A[np.tril_indices(K, -1)] = rng.standard_normal(K * (K - 1) // 2)
    LA = L @ A
    return LA @ LA.T


def sample_hyper(X, beta0, nu0, W0inv, rng):
    """Draw (mu, Lambda) | X from the Normal-Wishart posterior (paper Eq. 14, mu0 = 0).

    X is N x K. Uses the standard *centred* scatter matrix; see README for why this
    differs from the typeset Eq. 14.
    """
    N, K = X.shape
    xbar = X.mean(0)
    Xc = X - xbar
    beta_n, nu_n = beta0 + N, nu0 + N
    mu_n = N * xbar / beta_n
    Winv_n = W0inv + Xc.T @ Xc + (beta0 * N / beta_n) * np.outer(xbar, xbar)
    W_n = np.linalg.inv(Winv_n)
    W_n = 0.5 * (W_n + W_n.T)
    Lam = sample_wishart(W_n, nu_n, rng)
    Lam = 0.5 * (Lam + Lam.T)
    L = np.linalg.cholesky(beta_n * Lam)
    mu = mu_n + np.linalg.solve(L.T, rng.standard_normal(K))
    return mu, Lam


def sample_factors(F, ptr, idx, rr, mu, Lam, alpha, rng, max_nnz=20000):
    """Eq. 11-13 for every entity at once (vectorised, chunked to bound memory).

        Lambda*_e = Lam + alpha * sum_o F_o F_o^T
        mu*_e     = Lambda*_e^-1 (alpha * sum_o F_o r_o + Lam mu)

    F    : (n_other, K) factors of the opposite side (or augmented [1, F] for biases)
    ptr  : CSR pointer (n+1,)  idx : opposite-side index of each rating (sorted by entity)
    rr   : targets aligned with idx.  Entities without ratings fall back to the prior.
    """
    n, K = len(ptr) - 1, F.shape[1]
    Lmu = Lam @ mu
    out = np.empty((n, K))
    a = 0
    while a < n:
        b = int(np.searchsorted(ptr, ptr[a] + max_nnz, side="right")) - 1
        b = min(max(b, a + 1), n)
        m = b - a
        s, t = ptr[a], ptr[b]
        P = np.broadcast_to(Lam, (m, K, K)).copy()
        B = np.broadcast_to(Lmu, (m, K)).copy()
        if t > s:
            nz = np.diff(ptr[a:b + 1]) > 0
            starts = ptr[a:b][nz] - s          # start offsets of non-empty entities
            Fo = F[idx[s:t]]
            outer = Fo[:, :, None] * Fo[:, None, :]
            P[nz] += alpha * np.add.reduceat(outer, starts, axis=0)
            B[nz] += alpha * np.add.reduceat(Fo * rr[s:t, None], starts, axis=0)
        L = np.linalg.cholesky(P)
        mean = np.linalg.solve(P, B[..., None])[..., 0]
        z = rng.standard_normal((m, K, 1))
        out[a:b] = mean + np.linalg.solve(np.swapaxes(L, 1, 2), z)[..., 0]
        a = b
    return out


def augmented_prior(tau, Lam, mu_vec):
    """Prior over [bias, factor]: bias ~ N(0, 1/tau) independent of factor ~ N(mu_vec, Lam^-1)."""
    K = Lam.shape[0]
    P = np.zeros((K + 1, K + 1))
    P[0, 0] = tau
    P[1:, 1:] = Lam
    return np.concatenate([[0.0], mu_vec]), P


# --------------------------------------------------------------------------- #
# Posterior container
# --------------------------------------------------------------------------- #
@dataclass
class Posterior:
    """Stored Gibbs samples. Each sample is one full sweep (coherent state)."""
    mu: float
    U: np.ndarray                      # (S, N, K)
    V: np.ndarray                      # (S, M, K)
    muU: np.ndarray                    # (S, K)
    LamU: np.ndarray                   # (S, K, K)
    alpha: np.ndarray                  # (S,)
    b: np.ndarray | None = None        # (S, N) user biases
    c: np.ndarray | None = None        # (S, M) item biases
    tau_b: np.ndarray | None = None    # (S,)
    tau_c: np.ndarray | None = None    # (S,)
    n_chains: int = 1
    retained: np.ndarray | None = None  # sweep index of each stored sample (within a chain)
    trace: dict = field(default_factory=dict)   # name -> (n_chains, T)
    meta: dict = field(default_factory=dict)

    # -- shape helpers -------------------------------------------------------
    @property
    def n_samples(self): return self.U.shape[0]
    @property
    def n_users(self): return self.U.shape[1]
    @property
    def n_items(self): return self.V.shape[1]
    @property
    def K(self): return self.U.shape[2]
    @property
    def has_bias(self): return self.b is not None

    @staticmethod
    def concat(posts):
        p0 = posts[0]
        cat = lambda name: None if getattr(p0, name) is None else np.concatenate([getattr(p, name) for p in posts])
        trace = {k: np.stack([p.trace[k] for p in posts]) for k in p0.trace}
        return Posterior(
            mu=p0.mu, U=cat("U"), V=cat("V"), muU=cat("muU"), LamU=cat("LamU"), alpha=cat("alpha"),
            b=cat("b"), c=cat("c"), tau_b=cat("tau_b"), tau_c=cat("tau_c"),
            n_chains=len(posts), retained=p0.retained, trace=trace,
            meta={"fit_seconds": [p.meta.get("fit_seconds", 0.0) for p in posts]})

    # -- predictions (Eq. 10) -------------------------------------------------
    def pair_samples(self, u, i):
        """Noise-free per-sample scores for (u[n], i[n]) pairs -> (S, n)."""
        u, i = np.asarray(u), np.asarray(i)
        out = np.empty((self.n_samples, len(u)))
        for s in range(self.n_samples):
            p = np.einsum("nk,nk->n", self.U[s][u], self.V[s][i]) + self.mu
            if self.has_bias:
                p = p + self.b[s][u] + self.c[s][i]
            out[s] = p
        return out

    def predictive_std(self, ps):
        """Total predictive std = sqrt(Var_s[score] + E_s[1/alpha])."""
        epi = ps.var(0, ddof=1) if ps.shape[0] > 1 else np.zeros(ps.shape[1])
        return np.sqrt(epi + np.mean(1.0 / self.alpha))

    def predictive_interval(self, ps, level=0.9, rng=None, chunk=5000):
        """Central credible interval of the predictive distribution (score + Gaussian noise)."""
        rng = np.random.default_rng() if rng is None else rng
        q = [(1 - level) / 2, 1 - (1 - level) / 2]
        sd = 1.0 / np.sqrt(self.alpha)[:, None]
        lo, hi = [], []
        for a in range(0, ps.shape[1], chunk):
            blk = ps[:, a:a + chunk]
            draws = blk + rng.standard_normal(blk.shape) * sd
            l, h = np.quantile(draws, q, axis=0)
            lo.append(l); hi.append(h)
        return np.concatenate(lo), np.concatenate(hi)

    def score_matrix(self, users, with_std=False):
        """Posterior-mean (and epistemic std) scores for `users` x all items."""
        users = np.asarray(users)
        n, M, S = len(users), self.n_items, self.n_samples
        acc = np.zeros((n, M))
        acc2 = np.zeros((n, M)) if with_std else None
        for s in range(S):
            sc = (self.U[s][users] @ self.V[s].T).astype(np.float64) + self.mu
            if self.has_bias:
                sc += self.b[s][users][:, None] + self.c[s][None, :]
            acc += sc
            if with_std:
                acc2 += sc * sc
        mean = acc / S
        if not with_std:
            return mean
        var = np.maximum(acc2 / S - mean ** 2, 0.0) * S / max(S - 1, 1)
        return mean, np.sqrt(var)

    def user_scores(self, u, idx=None):
        """Per-sample scores of one warm user over all items -> (D, M); D = len(idx) or S."""
        sel = slice(None) if idx is None else np.asarray(idx)
        sc = (self.V[sel] @ self.U[sel, u][:, :, None])[..., 0].astype(np.float64) + self.mu
        if self.has_bias:
            sc += self.b[sel, u][:, None] + self.c[sel]
        return sc

    # -- cold start -----------------------------------------------------------
    def fold_in(self, items, ratings, rng=None, idx=None):
        """Posterior draw of a NEW user's parameters given (item, rating) pairs (may be empty).

        For every selected stored sample s we draw the user's (bias, factor) from its exact Gaussian
        conditional given V_s, c_s, (mu_U, Lambda_U)_s and alpha_s. With no ratings this is a draw from
        the population prior. Returns (U_new (D,K), b_new (D,)).
        """
        rng = np.random.default_rng() if rng is None else rng
        sel = np.arange(self.n_samples) if idx is None else np.asarray(idx)
        items = np.asarray(items, dtype=int).reshape(-1)
        r = np.asarray(ratings, dtype=float).reshape(-1)
        muU, LamU, alpha = self.muU[sel], self.LamU[sel].astype(np.float64), self.alpha[sel]
        S, K = muU.shape
        n = len(items)
        Vi = self.V[np.ix_(sel, items)].astype(np.float64)              # (S, n, K)
        if self.has_bias:
            X = np.concatenate([np.ones((S, n, 1)), Vi], axis=2)
            y = r[None, :] - self.mu - self.c[np.ix_(sel, items)]
            prior_P = np.zeros((S, K + 1, K + 1))
            prior_P[:, 0, 0] = self.tau_b[sel]
            prior_P[:, 1:, 1:] = LamU
            prior_h = np.zeros((S, K + 1))
            prior_h[:, 1:] = np.einsum("skl,sl->sk", LamU, muU)
        else:
            X, y = Vi, np.broadcast_to(r[None, :] - self.mu, (S, n))
            prior_P = LamU
            prior_h = np.einsum("skl,sl->sk", LamU, muU)
        P = prior_P + alpha[:, None, None] * np.einsum("snk,snl->skl", X, X)
        h = prior_h + alpha[:, None] * np.einsum("snk,sn->sk", X, y)
        L = np.linalg.cholesky(P)
        m = np.linalg.solve(P, h[..., None])[..., 0]
        z = rng.standard_normal((S, P.shape[1], 1))
        draw = m + np.linalg.solve(np.swapaxes(L, 1, 2), z)[..., 0]
        if self.has_bias:
            return draw[:, 1:], draw[:, 0]
        return draw, np.zeros(S)

    def cold_scores(self, items, ratings, rng=None, idx=None):
        """Per-sample scores of a new user over all items -> (D, M)."""
        sel = np.arange(self.n_samples) if idx is None else np.asarray(idx)
        U_new, b_new = self.fold_in(items, ratings, rng, sel)
        sc = (self.V[sel] @ U_new[:, :, None].astype(self.V.dtype))[..., 0].astype(np.float64) + self.mu
        if self.has_bias:
            sc += b_new[:, None] + self.c[sel]
        return sc

    # -- slimming ---------------------------------------------------------------
    def subset(self, n):
        """Keep ~n whole draws (evenly spaced, so every chain stays represented)."""
        S = self.n_samples
        idx = np.unique(np.linspace(0, S - 1, min(n, S)).round().astype(int))
        pick = lambda a: None if a is None else a[idx]
        return Posterior(mu=self.mu, U=self.U[idx], V=self.V[idx], muU=self.muU[idx], LamU=self.LamU[idx],
                         alpha=self.alpha[idx], b=pick(self.b), c=pick(self.c), tau_b=pick(self.tau_b),
                         tau_c=pick(self.tau_c), n_chains=self.n_chains, retained=self.retained,
                         trace=self.trace, meta=dict(self.meta, kept_samples=int(len(idx))))


# --------------------------------------------------------------------------- #
# Multi-chain runner
# --------------------------------------------------------------------------- #
def run_chains(fn, args, n_chains=1, seed=0, n_jobs=1, **kwargs) -> Posterior:
    """Run `n_chains` independent chains `fn(*args, seed=s, **kwargs)` and pool them."""
    seeds = [int(s) for s in np.random.SeedSequence(seed).generate_state(n_chains)]
    if n_jobs > 1 and n_chains > 1:
        with ProcessPoolExecutor(max_workers=min(n_jobs, n_chains)) as ex:
            futs = [ex.submit(fn, *args, seed=s, **kwargs) for s in seeds]
            posts = [f.result() for f in futs]
    else:
        posts = [fn(*args, seed=s, **kwargs) for s in seeds]
    return Posterior.concat(posts)
