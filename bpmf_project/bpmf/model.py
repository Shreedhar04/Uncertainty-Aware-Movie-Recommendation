"""Deployable wrapper around the two BPMF variants (original ids in, original ids out)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .als import group_by
from .bpmf import fit_bpmf
from .bpmf_bias import fit_bpmf_bias
from .core import Posterior
from .data import IdMap
from .diagnostics import chain_diagnostics

FORMAT_VERSION = 1


class BPMFRecommender:
    """Bayesian PMF recommender.

    use_bias=False -> paper-faithful BPMF.  use_bias=True -> BPMF with sampled biases (extension).
    """

    def __init__(self, use_bias=False, K=20, alpha=2.0, learn_alpha=False, n_burn=150,
                 n_samples=300, thin=1, n_chains=1, n_jobs=1, beta0=2.0, als_lam=10.0,
                 rating_range=(1.0, 5.0), seed=0, verbose=False):
        if learn_alpha and not use_bias:
            raise ValueError("learn_alpha is an extension and is only available with use_bias=True")
        self.cfg = dict(use_bias=use_bias, K=K, alpha=alpha, learn_alpha=learn_alpha, n_burn=n_burn,
                        n_samples=n_samples, thin=thin, n_chains=n_chains, beta0=beta0,
                        als_lam=als_lam, rating_range=list(rating_range), seed=seed)
        self.n_jobs, self.verbose = n_jobs, verbose
        self.post_: Posterior | None = None
        self.version_: str | None = None

    # ------------------------------------------------------------------ fit
    def fit(self, user, item, rating, val=None):
        """Fit on raw ids. `val`=(user, item, rating) is used only to monitor convergence."""
        c = self.cfg
        user, item, rating = np.asarray(user), np.asarray(item), np.asarray(rating, float)
        self.user_map_, self.item_map_ = IdMap.fit(user), IdMap.fit(item)
        u, i = self.user_map_.encode(user), self.item_map_.encode(item)
        nu, ni = len(self.user_map_), len(self.item_map_)
        if val is not None:
            val = (self.user_map_.encode(val[0], strict=False), self.item_map_.encode(val[1], strict=False),
                   np.asarray(val[2], float))
            keep = (val[0] >= 0) & (val[1] >= 0)
            val = (val[0][keep], val[1][keep], val[2][keep])
        common = dict(K=c["K"], alpha=c["alpha"], n_burn=c["n_burn"], n_samples=c["n_samples"],
                      thin=c["thin"], beta0=c["beta0"], als_lam=c["als_lam"], val=val,
                      verbose=self.verbose)
        if c["use_bias"]:
            self.post_ = fit_bpmf_bias(u, i, rating, nu, ni, n_chains=c["n_chains"], n_jobs=self.n_jobs,
                                       seed=c["seed"], learn_alpha=c["learn_alpha"], **common)
        else:
            self.post_ = fit_bpmf(u, i, rating, nu, ni, n_chains=c["n_chains"], n_jobs=self.n_jobs,
                                  seed=c["seed"], **common)
        order, ptr = group_by(u, nu)
        self.seen_idx_, self.seen_ptr_ = i[order], ptr
        self.diagnostics_ = chain_diagnostics(self.post_) if self.post_.n_samples >= 8 else {}
        return self

    def _check(self):
        if self.post_ is None:
            raise RuntimeError("model is not fitted")

    # ------------------------------------------------------ serving helpers
    def keep_samples(self, n):
        """Slim the posterior to ~n whole draws (smaller, faster to serve)."""
        self._check()
        self.post_ = self.post_.subset(n)
        return self

    def item_counts(self):
        return np.bincount(self.seen_idx_, minlength=self.post_.n_items)

    def seen_items(self, u):
        return self.seen_idx_[self.seen_ptr_[u]:self.seen_ptr_[u + 1]]

    def draw_indices(self, rng, max_draws):
        S = self.post_.n_samples
        return np.arange(S) if S <= max_draws else np.sort(rng.choice(S, max_draws, replace=False))

    # ---------------------------------------------------------- predictions
    def predict(self, user, item, return_std=False, clip=True):
        """Posterior-mean rating (Eq. 10). With return_std also the total predictive std."""
        self._check()
        u, i = self.user_map_.encode(user), self.item_map_.encode(item)
        ps = self.post_.pair_samples(u, i)
        mean = ps.mean(0)
        if clip:
            mean = np.clip(mean, *self.cfg["rating_range"])
        return (mean, self.post_.predictive_std(ps)) if return_std else mean

    def predict_interval(self, user, item, level=0.9, seed=None):
        """Central credible interval of the predictive distribution (includes observation noise)."""
        self._check()
        u, i = self.user_map_.encode(user), self.item_map_.encode(item)
        ps = self.post_.pair_samples(u, i)
        return self.post_.predictive_interval(ps, level, np.random.default_rng(seed))

    # -------------------------------------------------------- recommendation
    def _top_k(self, sc, k, exclude_idx, risk_aversion):
        mean, std = sc.mean(0), sc.std(0, ddof=1) if sc.shape[0] > 1 else np.zeros(sc.shape[1])
        score = mean - risk_aversion * std
        if len(exclude_idx):
            score = score.copy()
            score[exclude_idx] = -np.inf
        k = min(k, int(np.isfinite(score).sum()))
        top = np.argpartition(-score, k - 1)[:k]
        top = top[np.argsort(-score[top])]
        lo, hi = self.cfg["rating_range"]
        return [{"item": self.item_map_.ids[j], "score": float(score[j]),
                 "predicted_rating": float(np.clip(mean[j], lo, hi)), "std": float(std[j])} for j in top]

    def recommend(self, user, k=10, exclude_seen=True, risk_aversion=0.0):
        """Top-k items for a known user, ranked by posterior-mean score minus risk_aversion * std."""
        self._check()
        u = int(self.user_map_.encode(user)[0])
        excl = self.seen_idx_[self.seen_ptr_[u]:self.seen_ptr_[u + 1]] if exclude_seen else np.array([], int)
        return self._top_k(self.post_.user_scores(u), k, excl, risk_aversion)

    def known_items(self, items):
        return [x for x in items if x in self.item_map_._index]

    def recommend_cold_start(self, ratings, k=10, risk_aversion=0.0, exclude_rated=True, seed=None):
        """Recommendations for a NEW user from a few (item_id, rating) pairs - no refitting.
        Unknown items are ignored; raises ValueError if none are known."""
        self._check()
        pairs = [(x, r) for x, r in ratings if x in self.item_map_._index]
        if not pairs:
            raise ValueError("none of the supplied items are known to the model (use the service for zero-rating users)")
        items = self.item_map_.encode([p[0] for p in pairs])
        sc = self.post_.cold_scores(items, [p[1] for p in pairs], np.random.default_rng(seed))
        return self._top_k(sc, k, items if exclude_rated else np.array([], int), risk_aversion)

    # ------------------------------------------------------------ persistence
    def save(self, path):
        self._check()
        d = Path(path)
        d.mkdir(parents=True, exist_ok=True)
        p = self.post_
        arrays = dict(U=p.U, V=p.V, muU=p.muU, LamU=p.LamU, alpha=p.alpha, retained=p.retained,
                      seen_idx=self.seen_idx_, seen_ptr=self.seen_ptr_)
        for name in ("b", "c", "tau_b", "tau_c"):
            if getattr(p, name) is not None:
                arrays[name] = getattr(p, name)
        for k, v in p.trace.items():
            arrays[f"trace_{k}"] = v
        np.savez_compressed(d / "posterior.npz", **arrays)
        diag = {k: [float(x) for x in v] for k, v in self.diagnostics_.get("per_quantity", {}).items()}
        meta = dict(format=FORMAT_VERSION, version=self.version_ or d.name, config=self.cfg, mu=p.mu, n_chains=p.n_chains,
                    users=self.user_map_.ids, items=self.item_map_.ids,
                    max_rhat=self.diagnostics_.get("max_rhat"), min_ess=self.diagnostics_.get("min_ess"),
                    diagnostics=diag, fit_seconds=p.meta.get("fit_seconds"))
        (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        return d

    @classmethod
    def load(cls, path):
        d = Path(path)
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        if meta.get("format") != FORMAT_VERSION:
            raise ValueError(f"unsupported model format {meta.get('format')}")
        z = np.load(d / "posterior.npz", allow_pickle=False)
        cfg = meta["config"]
        m = cls(use_bias=cfg["use_bias"], K=cfg["K"], alpha=cfg["alpha"], learn_alpha=cfg["learn_alpha"],
                n_burn=cfg["n_burn"], n_samples=cfg["n_samples"], thin=cfg["thin"], n_chains=cfg["n_chains"],
                beta0=cfg["beta0"], als_lam=cfg["als_lam"], rating_range=tuple(cfg["rating_range"]),
                seed=cfg["seed"])
        opt = lambda k: z[k] if k in z.files else None
        m.post_ = Posterior(mu=meta["mu"], U=z["U"], V=z["V"], muU=z["muU"], LamU=z["LamU"], alpha=z["alpha"],
                            b=opt("b"), c=opt("c"), tau_b=opt("tau_b"), tau_c=opt("tau_c"),
                            n_chains=meta["n_chains"], retained=z["retained"],
                            trace={k[6:]: z[k] for k in z.files if k.startswith("trace_")},
                            meta={"fit_seconds": meta.get("fit_seconds")})
        m.version_ = meta.get("version") or d.name
        m.user_map_, m.item_map_ = IdMap(meta["users"]), IdMap(meta["items"])
        m.seen_idx_, m.seen_ptr_ = z["seen_idx"], z["seen_ptr"]
        m.diagnostics_ = {"max_rhat": meta.get("max_rhat"), "min_ess": meta.get("min_ess"),
                          "per_quantity": {k: tuple(v) for k, v in meta.get("diagnostics", {}).items()}}
        return m

    def summary(self):
        self._check()
        p = self.post_
        return dict(model="bpmf_bias" if self.cfg["use_bias"] else "bpmf", version=self.version_, n_users=p.n_users,
                    n_items=p.n_items, K=p.K, n_samples=p.n_samples, n_chains=p.n_chains,
                    max_rhat=self.diagnostics_.get("max_rhat"), min_ess=self.diagnostics_.get("min_ess"),
                    config=self.cfg)
