"""Retrain on the original ratings PLUS ratings collected by the app (stored users), save a new version.

    python -m bpmf.retrain --data u.data --db data/app.db --burn 500 --samples 500 --chains 3 --jobs 3 --out models/v2
Then hot-reload:  POST /admin/reload {"model_dir": "models/v2"}   (needs API_KEY)
"""
import argparse

import pandas as pd

from .store import Store
from .train import build_parser, fit_and_save, load_frame


def main(argv=None):
    ap = argparse.ArgumentParser(parents=[build_parser(add_help=False)], description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", required=True, help="app SQLite file (FEEDBACK_DB)")
    a = ap.parse_args(argv)
    base = load_frame(a)[["user", "item", "rating"]]
    new = pd.DataFrame(Store(a.db).all_ratings(), columns=["user", "item", "rating"])
    print(f"base ratings: {len(base)}  app ratings: {len(new)} from {new['user'].nunique() if len(new) else 0} users")
    df = pd.concat([base, new], ignore_index=True) if len(new) else base
    fit_and_save(df, a)


if __name__ == "__main__":
    main()
