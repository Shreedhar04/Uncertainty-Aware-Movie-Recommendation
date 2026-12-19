"""Fit on ALL ratings and save a deployable model directory.

    python -m bpmf.train --data u.data --model bias --learn-alpha --burn 500 --samples 500 --chains 3 --jobs 3 --out models/v1
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .data import load_movielens_100k, load_ratings_csv, make_synthetic
from .model import BPMFRecommender


def build_parser(add_help=True):
    ap = argparse.ArgumentParser(description=__doc__, add_help=add_help,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="ml-100k folder or u.data")
    ap.add_argument("--csv", help="generic csv with user,item,rating columns")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--model", choices=["paper", "bias"], default="bias")
    ap.add_argument("--learn-alpha", action="store_true", help="bias model only (extension)")
    ap.add_argument("--K", type=int, default=20)
    ap.add_argument("--alpha", type=float, default=2.0)
    ap.add_argument("--burn", type=int, default=150)
    ap.add_argument("--samples", type=int, default=300)
    ap.add_argument("--thin", type=int, default=1)
    ap.add_argument("--chains", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--keep-samples", type=int, default=0, help="slim the saved posterior to ~N draws (0 = keep all)")
    ap.add_argument("--version", default=None, help="model version label (default: output folder name)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    return ap


def load_frame(a):
    if a.synthetic:
        return make_synthetic(300, 400, seed=1)
    if a.csv:
        return load_ratings_csv(a.csv)
    if a.data:
        return load_movielens_100k(a.data)
    raise SystemExit("give --data, --csv or --synthetic")


def fit_and_save(df, a):
    m = BPMFRecommender(use_bias=a.model == "bias", K=a.K, alpha=a.alpha, learn_alpha=a.learn_alpha,
                        n_burn=a.burn, n_samples=a.samples, thin=a.thin, n_chains=a.chains, n_jobs=a.jobs,
                        seed=a.seed, verbose=True)
    m.fit(df["user"].values, df["item"].values, df["rating"].values)
    if a.keep_samples:
        m.keep_samples(a.keep_samples)
    m.version_ = a.version or Path(a.out).name
    m.save(a.out)
    print("saved ->", a.out, m.summary())
    return m


def main(argv=None):
    a = build_parser().parse_args(argv)
    fit_and_save(load_frame(a), a)


if __name__ == "__main__":
    main()
