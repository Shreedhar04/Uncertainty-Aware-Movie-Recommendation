"""Shrink an existing model to ~N whole posterior draws (faster, smaller, same format).

    python -m bpmf.slim --model models/v1 --keep 200 --out models/v1-slim
"""
import argparse
from pathlib import Path

from .model import BPMFRecommender


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--keep", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--version", default=None)
    a = ap.parse_args(argv)
    m = BPMFRecommender.load(a.model)
    before = m.post_.n_samples
    m.keep_samples(a.keep)
    m.version_ = a.version or Path(a.out).name
    m.save(a.out)
    print(f"slimmed {before} -> {m.post_.n_samples} draws; saved -> {a.out}")


if __name__ == "__main__":
    main()
