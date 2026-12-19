"""Recommendation strategies (greedy / Thompson sampling / periodic uncertainty slots) and switch logic."""
from __future__ import annotations

import hashlib

import numpy as np

from .config import STRATEGIES, Settings

__all__ = ["STRATEGIES", "available", "assign_arm", "resolve", "stage_of", "select"]


def available(s: Settings):
    """Strategies the server currently allows. Greedy can never be switched off."""
    out = ["greedy"]
    if s.exploration_enabled:
        if s.thompson_enabled:
            out.append("thompson")
        if s.periodic_enabled:
            out.append("periodic")
    return out


def assign_arm(key, arms, salt=""):
    """Deterministic A/B arm from a stable user key."""
    h = int(hashlib.sha256(f"{salt}:{key}".encode()).hexdigest()[:8], 16)
    return arms[h % len(arms)]


def resolve(requested, s: Settings, user_key=None):
    """Decide which strategy is actually served. Returns (served, reason).

    reason: requested | active_strategy | ab_assignment | override_not_allowed |
            exploration_disabled | thompson_disabled | periodic_disabled
    """
    avail = available(s)
    req = None if requested in (None, "auto") else requested
    if req is None and s.ab_mode and user_key is not None and len(avail) > 1:
        return assign_arm(user_key, avail, s.ab_salt), "ab_assignment"
    if req is None:
        target, why = s.active_strategy, "active_strategy"
    elif s.allow_request_override:
        target, why = req, "requested"
    elif req == s.active_strategy:
        target, why = req, "requested"
    else:
        target, why = s.active_strategy, "override_not_allowed"
    if target in avail:
        return target, why
    return "greedy", ("exploration_disabled" if not s.exploration_enabled else f"{target}_disabled")


def stage_of(n_ratings, s: Settings):
    if n_ratings < s.stage_warming_at:
        return "cold"
    return "warming" if n_ratings < s.stage_warm_at else "warm"


def _topk(score, exclude, k):
    score = np.array(score, dtype=float, copy=True)
    if len(exclude):
        score[np.asarray(exclude, dtype=int)] = -np.inf
    k = min(int(k), int(np.isfinite(score).sum()))
    if k <= 0:
        return np.array([], dtype=int)
    top = np.argpartition(-score, k - 1)[:k]
    return top[np.argsort(-score[top], kind="stable")]


def select(sc, strategy, k, exclude, adj, rng, risk=0.0, slots=2, pool=200, explore_active=True):
    """Pick a ranked list from per-draw scores `sc` (D, M).

    greedy   : rank by posterior mean (+ cold-start popularity blend `adj`, - risk*std)
    thompson : rank by ONE randomly chosen posterior draw (all items scored by the same draw)
    periodic : (k - slots) greedy items, then `slots` items from the top-`pool` by mean with the
               highest posterior std (only on rounds where `explore_active`)
    Returns (order, score, mean, std, explore_flags, exploring) - all aligned with `order`.
    """
    D, M = sc.shape
    mean = sc.mean(0)
    std = sc.std(0, ddof=1) if D > 1 else np.zeros(M)
    base = mean + adj - risk * std
    greedy_top = _topk(base, exclude, k)
    if strategy == "thompson":
        score = sc[int(rng.integers(D))] + adj
        order = _topk(score, exclude, k)
        explore = ~np.isin(order, greedy_top)
        return order, score[order], mean[order], std[order], explore, True
    if strategy == "periodic" and explore_active:
        slots = int(max(0, min(slots, k - 1)))
        head = _topk(base, exclude, k - slots)
        pool_idx = _topk(base, exclude, max(int(pool), k))          # the top-`pool` items by mean ...
        cand = pool_idx[~np.isin(pool_idx, head)]                   # ... minus those already shown greedily
        tail = cand[np.argsort(-std[cand], kind="stable")][:slots]   # most uncertain first
        order = np.concatenate([head, tail]).astype(int)
        explore = np.r_[np.zeros(len(head), bool), np.ones(len(tail), bool)]
        return order, base[order], mean[order], std[order], explore, slots > 0
    return greedy_top, base[greedy_top], mean[greedy_top], std[greedy_top], np.zeros(len(greedy_top), bool), False
