"""ALS matrix factorization (ridge updates), with or without biases.

NOTE: re-implemented from the written description of active_learning_mf.py
(rating ~ mu + b_u + b_i + p_u.q_i, K=20, lambda=10, 15 iterations). Sanity-check
against your original: warm held-out RMSE should be ~0.90-0.925 on ML-100K.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ALSModel:
    mu: float
    bu: np.ndarray
    bi: np.ndarray
    P: np.ndarray
    Q: np.ndarray
    use_bias: bool
    lam: float

    def predict(self, u, i):
        return self.mu + self.bu[u] + self.bi[i] + np.einsum("nk,nk->n", self.P[u], self.Q[i])


def group_by(keys: np.ndarray, n: int):
    """Return (order, ptr) so that rows of entity e are order[ptr[e]:ptr[e+1]]."""
    order = np.argsort(keys, kind="stable")
    ptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(keys, minlength=n), out=ptr[1:])
    return order, ptr


def fit_als(u, i, r, n_users, n_items, k=20, lam=10.0, iters=15, use_bias=True,
            mu=None, seed=0, init_scale=0.1) -> ALSModel:
    rng = np.random.default_rng(seed)
    mu = float(np.mean(r)) if mu is None else float(mu)
    P = np.zeros((n_users, k))
    Q = rng.normal(0, init_scale, (n_items, k))
    bu, bi = np.zeros(n_users), np.zeros(n_items)

    ou, pu = group_by(u, n_users)
    oi, pi = group_by(i, n_items)
    u_items, u_r = i[ou], r[ou]
    i_users, i_r = u[oi], r[oi]
    Q[np.diff(pi) == 0] = 0.0
    d = k + 1 if use_bias else k
    reg = lam * np.eye(d)

    for _ in range(iters):
        for a in range(n_users):
            s, t = pu[a], pu[a + 1]
            if s == t:
                continue
            it = u_items[s:t]
            if use_bias:
                X = np.hstack([np.ones((t - s, 1)), Q[it]])
                y = u_r[s:t] - mu - bi[it]
            else:
                X, y = Q[it], u_r[s:t] - mu
            th = np.linalg.solve(X.T @ X + reg, X.T @ y)
            if use_bias:
                bu[a], P[a] = th[0], th[1:]
            else:
                P[a] = th
        for b in range(n_items):
            s, t = pi[b], pi[b + 1]
            if s == t:
                continue
            us = i_users[s:t]
            if use_bias:
                X = np.hstack([np.ones((t - s, 1)), P[us]])
                y = i_r[s:t] - mu - bu[us]
            else:
                X, y = P[us], i_r[s:t] - mu
            th = np.linalg.solve(X.T @ X + reg, X.T @ y)
            if use_bias:
                bi[b], Q[b] = th[0], th[1:]
            else:
                Q[b] = th
    return ALSModel(mu, bu, bi, P, Q, use_bias, lam)


def rmse_mae(pred, true):
    e = np.clip(pred, 1, 5) - true
    return float(np.sqrt(np.mean(e ** 2))), float(np.mean(np.abs(e)))
