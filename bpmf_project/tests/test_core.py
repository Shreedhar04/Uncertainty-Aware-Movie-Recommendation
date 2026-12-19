import numpy as np
import pytest

from bpmf.als import group_by
from bpmf.core import sample_factors, sample_hyper, sample_wishart
from bpmf.diagnostics import ess, rhat


def test_group_by_csr():
    keys = np.array([2, 0, 2, 1, 0, 2])
    order, ptr = group_by(keys, 4)
    assert ptr.tolist() == [0, 2, 3, 6, 6]
    for e in range(4):
        assert (keys[order[ptr[e]:ptr[e + 1]]] == e).all()


def test_wishart_mean():
    rng = np.random.default_rng(0)
    W = np.array([[2.0, 0.3], [0.3, 1.0]])
    nu = 7
    m = np.mean([sample_wishart(W, nu, rng) for _ in range(6000)], axis=0)
    np.testing.assert_allclose(m, nu * W, rtol=0.05)


def test_hyper_recovers_gaussian():
    rng = np.random.default_rng(1)
    Sigma = np.array([[1.0, 0.4, 0], [0.4, 2.0, 0], [0, 0, 0.5]])
    X = rng.multivariate_normal([1.0, -2.0, 0.5], Sigma, 20000)
    mus, Lams = zip(*[sample_hyper(X, 2.0, 3.0, np.eye(3), rng) for _ in range(200)])
    np.testing.assert_allclose(np.mean(mus, 0), [1.0, -2.0, 0.5], atol=0.05)
    np.testing.assert_allclose(np.linalg.inv(np.mean(Lams, 0)), Sigma, rtol=0.1, atol=0.05)


def test_sample_factors_matches_analytic_posterior():
    """Chunked vectorised sampler (incl. an empty entity) vs. brute-force Gaussian posterior."""
    rng = np.random.default_rng(2)
    K, n_other = 3, 6
    F = rng.normal(size=(n_other, K))
    ent = np.array([0, 0, 0, 1, 1, 3, 3, 3, 3])          # entity 2 has no ratings
    idx = np.array([0, 1, 2, 3, 4, 0, 2, 4, 5])
    rr = rng.normal(size=len(ent))
    order, ptr = group_by(ent, 4)
    mu, A = rng.normal(size=K), rng.normal(size=(K, K))
    Lam, alpha = A @ A.T + np.eye(K), 1.7
    draws = np.stack([sample_factors(F, ptr, idx[order], rr[order], mu, Lam, alpha,
                                     np.random.default_rng(s), max_nnz=3) for s in range(4000)])
    for e in range(4):
        sel = ent == e
        P = Lam + alpha * F[idx[sel]].T @ F[idx[sel]]
        m = np.linalg.solve(P, alpha * F[idx[sel]].T @ rr[sel] + Lam @ mu)
        np.testing.assert_allclose(draws[:, e].mean(0), m, atol=0.06)
        np.testing.assert_allclose(np.cov(draws[:, e].T), np.linalg.inv(P), atol=0.06)


def test_rhat_ess_iid_vs_correlated():
    rng = np.random.default_rng(3)
    iid = rng.normal(size=(4, 1000))
    assert rhat(iid) < 1.02
    assert 0.6 * 4000 < ess(iid) < 1.4 * 4000
    ar = np.zeros((4, 1000))
    for t in range(1, 1000):
        ar[:, t] = 0.9 * ar[:, t - 1] + rng.normal(size=4)
    assert ess(ar) < 0.2 * 4000          # true ESS ~ N(1-rho)/(1+rho) ~ 210
