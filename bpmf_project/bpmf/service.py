"""Orchestration: model + catalog + settings -> recommendation responses (used by the API)."""
from __future__ import annotations

import uuid

import numpy as np

from .catalog import Catalog
from .config import Settings
from .model import BPMFRecommender
from .strategies import resolve, select, stage_of


class RecommenderService:
    def __init__(self, model: BPMFRecommender, settings: Settings, catalog: Catalog | None = None):
        self.settings = settings
        self.catalog = catalog or Catalog()
        self.set_model(model)

    def set_model(self, model: BPMFRecommender):
        self.model = model
        lp = np.log1p(model.item_counts().astype(float))
        self.counts = model.item_counts()
        self.zpop = (lp - lp.mean()) / (lp.std() + 1e-9)
        self._onboard = {}

    # ------------------------------------------------------------------ helpers
    def _item_out(self, idx, rank, score, mean, std, explore):
        iid = self.model.item_map_.ids[int(idx)]
        lo, hi = self.model.cfg["rating_range"]
        return {"item": iid, **self.catalog.info(iid), "rank": rank, "predicted_rating": float(np.clip(mean, lo, hi)),
                "score": float(score), "std": float(std), "explore": bool(explore), "slot": rank}

    def recommend(self, *, user=None, ratings=None, k=10, strategy=None, user_key=None, round_=0,
                  explore_slots=None, explore_every=None, seed=None, exclude_rated=True, risk_aversion=0.0):
        """Recommend for a trained user (`user`) or for a new / stored user given `ratings`
        (a list of (item_id, rating); an empty list is a brand-new account)."""
        if (user is None) == (ratings is None):
            raise ValueError("give exactly one of `user` or `ratings`")
        s, m = self.settings, self.model
        rng = np.random.default_rng(seed)
        idx = m.draw_indices(rng, s.max_draws)
        ignored = []
        if user is not None:
            u = int(m.user_map_.encode(user)[0])                      # KeyError -> unknown user
            seen = m.seen_items(u)
            sc = m.post_.user_scores(u, idx)
            n_ratings, exclude = len(seen), (seen if exclude_rated else np.array([], int))
            user_key = user_key if user_key is not None else f"user:{user}"
        else:
            dedup = {}
            for it, r in ratings:
                dedup[it] = r
            known = [(it, r) for it, r in dedup.items() if it in m.item_map_._index]
            ignored = [it for it in dedup if it not in m.item_map_._index]
            items = m.item_map_.encode([it for it, _ in known]) if known else np.array([], int)
            sc = m.post_.cold_scores(items, [r for _, r in known], rng, idx)
            n_ratings, exclude = len(known), (items if exclude_rated else np.array([], int))
        mean = sc.mean(0)
        w = s.cold_pop_weight * max(0.0, 1.0 - n_ratings / s.cold_until) if s.cold_until > 0 else 0.0
        adj = w * mean.std() * self.zpop if w > 0 else 0.0
        served, reason = resolve(strategy, s, user_key)
        every = max(1, min(explore_every or s.explore_every, 100))
        slots = max(0, min(explore_slots if explore_slots is not None else s.explore_slots, s.max_explore_slots))
        order, score, mu, sd, explore, exploring = select(
            sc, served, int(k), exclude, adj, rng, risk=risk_aversion, slots=slots, pool=s.candidate_pool,
            explore_active=(round_ % every == 0))
        items = [self._item_out(i, r, score[r], mu[r], sd[r], explore[r]) for r, i in enumerate(order)]
        return {"request_id": uuid.uuid4().hex, "user": user, "n_ratings": int(n_ratings),
                "stage": stage_of(n_ratings, s), "strategy_requested": None if strategy in (None, "auto") else strategy,
                "strategy_served": served, "reason": reason, "exploration_enabled": s.exploration_enabled,
                "explore_active": bool(exploring), "model_version": m.version_, "ignored_items": ignored,
                "items": items}

    def onboarding_items(self, n=10):
        """Popular items whose scores vary most across posterior draws (most informative to rate),
        with a cap per primary genre for variety."""
        if n in self._onboard:
            return self._onboard[n]
        p, m = self.model.post_, self.model
        rng = np.random.default_rng(0)
        idx = m.draw_indices(rng, 200)
        avg_user = (p.V[idx] @ p.muU[idx][:, :, None].astype(p.V.dtype))[..., 0].astype(float)
        if p.has_bias:
            avg_user = avg_user + p.c[idx]
        spread = avg_user.std(0)
        pool = np.argsort(-self.counts)[:max(300, 3 * n)]
        order = pool[np.argsort(-spread[pool], kind="stable")]
        cap, per, chosen = max(1, int(np.ceil(n / 5))), {}, []
        for j in order:
            g = (self.catalog.info(m.item_map_.ids[j])["genres"] or ["?"])[0]
            if per.get(g, 0) < cap:
                chosen.append(j)
                per[g] = per.get(g, 0) + 1
            if len(chosen) == n:
                break
        chosen += [j for j in order if j not in chosen][:max(0, n - len(chosen))]
        out = [{"item": m.item_map_.ids[j], **self.catalog.info(m.item_map_.ids[j]), "n_ratings": int(self.counts[j])}
               for j in chosen]
        self._onboard[n] = out
        return out
