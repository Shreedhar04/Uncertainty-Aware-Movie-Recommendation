"""Data loading, id mapping, per-user splits and a synthetic generator (for tests/demos)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


class IdMap:
    """Bidirectional map between raw ids (int or str) and contiguous indices 0..n-1."""

    def __init__(self, ids):
        self.ids = list(ids)
        self._index = pd.Index(self.ids)

    @classmethod
    def fit(cls, raw):
        return cls(np.unique(np.asarray(raw)).tolist())

    def __len__(self): return len(self.ids)

    def encode(self, raw, strict=True):
        raw = np.atleast_1d(np.asarray(raw))
        idx = self._index.get_indexer(raw)
        if strict and (idx < 0).any():
            raise KeyError(f"unknown ids: {raw[idx < 0][:5].tolist()}")
        return idx.astype(np.int64)

    def decode(self, idx):
        return [self.ids[j] for j in np.atleast_1d(idx)]


def load_movielens_100k(path) -> pd.DataFrame:
    """Read MovieLens 100K `u.data` (tab separated: user, item, rating, timestamp).
    `path` may be the file itself or the extracted `ml-100k` directory."""
    p = Path(path)
    if p.is_dir():
        p = p / "u.data"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found. Download ml-100k from https://grouplens.org/datasets/movielens/100k/")
    return pd.read_csv(p, sep="\t", names=["user", "item", "rating", "timestamp"])


def load_ratings_csv(path, user_col="user", item_col="item", rating_col="rating", sep=",") -> pd.DataFrame:
    df = pd.read_csv(path, sep=sep)
    return df[[user_col, item_col, rating_col]].rename(
        columns={user_col: "user", item_col: "item", rating_col: "rating"})


def split_per_user(user, fracs=(0.8, 0.1, 0.1), seed=0, min_for_holdout=3):
    """Seeded per-user random split -> dict(train/val/test -> index arrays).

    Users with fewer than `min_for_holdout` ratings keep everything in train.
    Every user keeps at least one training rating.
    """
    user = np.asarray(user)
    n = len(user)
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(n), user))
    us = user[order]
    _, first, cnt = np.unique(us, return_index=True, return_counts=True)
    rank = np.arange(n) - np.repeat(first, cnt)
    c = np.repeat(cnt, cnt)
    ok = c >= min_for_holdout
    n_te = np.where(ok, np.maximum(1, np.rint(c * fracs[2])), 0).astype(int)
    n_va = np.where(ok, np.maximum(1, np.rint(c * fracs[1])), 0).astype(int)
    n_tr = np.maximum(c - n_te - n_va, 1)
    which = np.where(rank < n_tr, 0, np.where(rank < n_tr + n_va, 1, 2))
    return {"train": np.sort(order[which == 0]), "val": np.sort(order[which == 1]),
            "test": np.sort(order[which == 2])}


def make_synthetic(n_users=300, n_items=400, K=5, density=0.10, seed=0, path=None) -> pd.DataFrame:
    """Low-rank + bias ratings on a 1-5 scale in MovieLens format (for tests / smoke runs only)."""
    rng = np.random.default_rng(seed)
    P, Q = rng.normal(0, .7, (n_users, K)), rng.normal(0, .7, (n_items, K))
    bu, bi = rng.normal(0, .35, n_users), rng.normal(0, .5, n_items)
    pop = rng.pareto(1.5, n_items) + 1.0
    pop /= pop.sum()
    rows = []
    for a in range(n_users):
        n_a = max(20, int(rng.poisson(density * n_items)))
        items = rng.choice(n_items, size=min(n_a, n_items), replace=False, p=pop)
        raw = 3.5 + bu[a] + bi[items] + Q[items] @ P[a] + rng.normal(0, .6, len(items))
        rows.append(pd.DataFrame({"user": a + 1, "item": items + 1,
                                  "rating": np.clip(np.rint(raw), 1, 5).astype(int)}))
    df = pd.concat(rows, ignore_index=True)
    df["timestamp"] = 0
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, sep="\t", header=False, index=False)
    return df
