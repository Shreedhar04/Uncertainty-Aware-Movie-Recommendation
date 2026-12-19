"""Evaluation harness: BPMF (paper), BPMF + biases, MAP-ALS baselines and popularity.

    python -m bpmf.evaluate --data /path/to/ml-100k --models all --chains 3 --seeds 0 1 2
    python -m bpmf.evaluate --synthetic --quick            # smoke test, no dataset needed
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .als import fit_als, group_by
from .bpmf import fit_bpmf
from .bpmf_bias import fit_bpmf_bias
from .data import IdMap, load_movielens_100k, make_synthetic, split_per_user
from .diagnostics import chain_diagnostics
from .metrics import (error_by_std, interval_coverage, mae, mixture_nll, ranking_metrics, rmse)

ALL_MODELS = ["popularity", "als", "als_bias", "bpmf", "bpmf_bias", "bpmf_bias_alpha"]


@dataclass
class Split:
    n_users: int
    n_items: int
    tr: tuple
    va: tuple
    te: tuple
    eval_users: np.ndarray
    relevant: list
    seen: list


def build_split(df, seed, threshold, fracs=(0.8, 0.1, 0.1)) -> Split:
    um, im = IdMap.fit(df["user"].values), IdMap.fit(df["item"].values)
    u, i = um.encode(df["user"].values), im.encode(df["item"].values)
    r = df["rating"].values.astype(float)
    sp = split_per_user(u, fracs, seed)
    tr, va, te = [(u[sp[k]], i[sp[k]], r[sp[k]]) for k in ("train", "val", "test")]
    n_users, n_items = len(um), len(im)
    # relevant = held-out TEST items with rating >= threshold; candidates exclude train + val items
    rel_mask = te[2] >= threshold
    o, p = group_by(te[0][rel_mask], n_users)
    rel_items = te[1][rel_mask][o]
    eval_users = np.flatnonzero(np.diff(p) > 0)
    relevant = [rel_items[p[x]:p[x + 1]] for x in eval_users]
    su, si = np.concatenate([tr[0], va[0]]), np.concatenate([tr[1], va[1]])
    o2, p2 = group_by(su, n_users)
    seen = [si[o2][p2[x]:p2[x + 1]] for x in eval_users]
    return Split(n_users, n_items, tr, va, te, eval_users, relevant, seen)


def _rank(sp, scores, ks, suffix=""):
    m = ranking_metrics(scores, sp.relevant, sp.seen, ks)
    return {k + suffix: v for k, v in m.items()}


def eval_popularity(sp, ks):
    cnt = np.bincount(sp.tr[1], minlength=sp.n_items).astype(float)
    return _rank(sp, np.tile(cnt, (len(sp.eval_users), 1)), ks)


def eval_als(sp, ks, bias, K, lam, seed):
    t0 = time.perf_counter()
    u, i, r = sp.tr
    mu = float(r.mean())
    if bias:
        m = fit_als(u, i, r, sp.n_users, sp.n_items, k=K, lam=lam, iters=15, use_bias=True, mu=mu, seed=seed)
    else:
        m = fit_als(u, i, r - mu, sp.n_users, sp.n_items, k=K, lam=lam, iters=15, use_bias=False, mu=0.0, seed=seed)
    pred = lambda a, b: m.predict(a, b) + (0.0 if bias else mu)
    out = {"val_rmse": rmse(pred(sp.va[0], sp.va[1]), sp.va[2]),
           "rmse": rmse(pred(sp.te[0], sp.te[1]), sp.te[2]),
           "mae": mae(pred(sp.te[0], sp.te[1]), sp.te[2])}
    sc = m.P[sp.eval_users] @ m.Q.T + mu
    if bias:
        sc = sc + m.bu[sp.eval_users][:, None] + m.bi[None, :]
    out.update(_rank(sp, sc, ks))
    out["seconds"] = time.perf_counter() - t0
    return out


def eval_bpmf(sp, ks, model, args, seed):
    u, i, r = sp.tr
    kw = dict(K=args.K, n_burn=args.burn, n_samples=args.samples, beta0=args.beta0, als_lam=args.als_lam,
              val=sp.va, verbose=args.verbose, n_chains=args.chains, n_jobs=args.jobs, seed=seed)
    t0 = time.perf_counter()
    if model == "bpmf":
        post = fit_bpmf(u, i, r, sp.n_users, sp.n_items, alpha=args.alpha, **kw)
    else:
        post = fit_bpmf_bias(u, i, r, sp.n_users, sp.n_items, alpha=args.alpha,
                             learn_alpha=(model == "bpmf_bias_alpha"), **kw)
    fit_s = time.perf_counter() - t0
    y = sp.te[2]
    ps = post.pair_samples(sp.te[0], sp.te[1])
    mean = ps.mean(0)
    std = post.predictive_std(ps)
    lo, hi = post.predictive_interval(ps, 0.9, np.random.default_rng(seed))
    vmean = post.pair_samples(sp.va[0], sp.va[1]).mean(0)
    out = {"val_rmse": rmse(vmean, sp.va[2]), "rmse": rmse(mean, y), "mae": mae(mean, y),
           "coverage90": interval_coverage(y, lo, hi), "interval_width90": float((hi - lo).mean()),
           "nll": mixture_nll(y, ps, post.alpha), "mean_alpha": float(post.alpha.mean())}
    bins = error_by_std(y, mean, std, 4)
    out.update({f"rmse_std_q{j+1}": v for j, v in enumerate(bins)})
    msc, ssc = post.score_matrix(sp.eval_users, with_std=True)
    out.update(_rank(sp, msc, ks))
    out.update(_rank(sp, msc - args.risk * ssc, ks, suffix="_lcb"))
    d = chain_diagnostics(post)
    out.update(max_rhat=d["max_rhat"], min_ess=d["min_ess"], seconds=fit_s)
    return out


def run_seed(df, args, seed):
    sp = build_split(df, seed, args.threshold)
    ks = tuple(args.k)
    print(f"[seed {seed}] users={sp.n_users} items={sp.n_items} train={len(sp.tr[2])} val={len(sp.va[2])} "
          f"test={len(sp.te[2])} | ranking users={len(sp.eval_users)} (rating >= {args.threshold})", flush=True)
    res = {}
    for m in args.models:
        print(f"[seed {seed}] {m} ...", flush=True)
        if m == "popularity":
            res[m] = eval_popularity(sp, ks)
        elif m in ("als", "als_bias"):
            res[m] = eval_als(sp, ks, m == "als_bias", args.K, args.als_lam, seed)
        else:
            res[m] = eval_bpmf(sp, ks, m, args, seed)
    return res


def _fmt(vals, digits=4):
    v = np.array([x for x in vals if x is not None], float)
    if len(v) == 0 or np.isnan(v).all():
        return "-"
    return f"{v.mean():.{digits}f}" + (f" +/- {v.std(ddof=1):.{digits}f}" if len(v) > 1 else "")


def make_tables(all_res, models, ks):
    def col(m, key): return [s[m][key] for s in all_res if key in s[m]]
    head = ["RMSE", "MAE"] + [f"P@{k}" for k in ks] + [f"NDCG@{k}" for k in ks] + [f"Hit@{k}" for k in ks]
    keys = ["rmse", "mae"] + [f"precision@{k}" for k in ks] + [f"ndcg@{k}" for k in ks] + [f"hit@{k}" for k in ks]
    t1 = ["| model | " + " | ".join(head) + " |", "|" + "---|" * (len(head) + 1)]
    for m in models:
        t1.append(f"| {m} | " + " | ".join(_fmt(col(m, k)) for k in keys) + " |")
    bay = [m for m in models if m.startswith("bpmf")]
    t2 = t3 = []
    if bay:
        h2 = ["val RMSE", "90% coverage", "90% width", "NLL", "mean alpha", "max R-hat", "min ESS", "sec/chain-set"]
        k2 = ["val_rmse", "coverage90", "interval_width90", "nll", "mean_alpha", "max_rhat", "min_ess", "seconds"]
        t2 = ["", "**Uncertainty and convergence (Bayesian models)**", "",
              "| model | " + " | ".join(h2) + " |", "|" + "---|" * (len(h2) + 1)]
        for m in bay:
            t2.append(f"| {m} | " + " | ".join(_fmt(col(m, k), 3 if k != "min_ess" else 0) for k in k2) + " |")
        h3 = [f"{a}{s}" for s in ("", " (mean-1sd)") for a in [f"P@{ks[-1]} ", f"NDCG@{ks[-1]} "]]
        k3 = [f"precision@{ks[-1]}", f"ndcg@{ks[-1]}", f"precision@{ks[-1]}_lcb", f"ndcg@{ks[-1]}_lcb"]
        t3 = ["", "**Ranking by posterior mean vs. uncertainty-penalised score**", "",
              "| model | " + " | ".join(h3) + " |", "|" + "---|" * (len(h3) + 1)]
        for m in bay:
            t3.append(f"| {m} | " + " | ".join(_fmt(col(m, k)) for k in k3) + " |")
        t3 += ["", "**RMSE by predictive-std quartile (low -> high; should increase)**", "",
               "| model | q1 | q2 | q3 | q4 |", "|---|---|---|---|---|"]
        for m in bay:
            t3.append(f"| {m} | " + " | ".join(_fmt(col(m, f"rmse_std_q{j}")) for j in range(1, 5)) + " |")
    return "\n".join(t1 + t2 + t3)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="path to ml-100k directory or u.data")
    ap.add_argument("--synthetic", action="store_true", help="use generated data (smoke tests only)")
    ap.add_argument("--models", nargs="+", default=["all"], choices=ALL_MODELS + ["all"])
    ap.add_argument("--K", type=int, default=20)
    ap.add_argument("--burn", type=int, default=150)
    ap.add_argument("--samples", type=int, default=300)
    ap.add_argument("--chains", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=1, help="processes for parallel chains")
    ap.add_argument("--alpha", type=float, default=2.0)
    ap.add_argument("--beta0", type=float, default=2.0)
    ap.add_argument("--als-lam", type=float, default=10.0)
    ap.add_argument("--threshold", type=float, default=4.0, help="rating >= threshold counts as relevant")
    ap.add_argument("--k", type=int, nargs="+", default=[5, 10])
    ap.add_argument("--risk", type=float, default=1.0, help="c in the (mean - c*std) ranking")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true", help="tiny settings for smoke tests")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)
    if "all" in a.models:
        a.models = ALL_MODELS
    if a.quick:
        a.burn, a.samples, a.chains = 20, 40, 2
    return a


def main(argv=None):
    args = parse_args(argv)
    if args.synthetic:
        df = make_synthetic(300, 400, seed=1)
    elif args.data:
        df = load_movielens_100k(args.data)
    else:
        raise SystemExit("give --data /path/to/ml-100k or --synthetic")
    all_res = [run_seed(df, args, s) for s in args.seeds]
    table = make_tables(all_res, args.models, tuple(args.k))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = {k: v for k, v in vars(args).items()}
    (out / "results.json").write_text(json.dumps({"config": cfg, "per_seed": dict(zip(map(str, args.seeds), all_res))},
                                                  indent=2, default=float), encoding="utf-8")
    note = (f"\n\nSettings: K={args.K}, burn-in={args.burn}, samples={args.samples}/chain x {args.chains} chains, "
            f"alpha={args.alpha}, relevance >= {args.threshold}, seeds={args.seeds}. "
            f"Candidates exclude train+val items; users without a relevant test item are skipped.")
    (out / "results.md").write_text(table + note + "\n", encoding="utf-8")
    print("\n" + table + note)


if __name__ == "__main__":
    main()
