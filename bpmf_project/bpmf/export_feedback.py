"""Export the feedback log to CSV:  python -m bpmf.export_feedback --db data/app.db --out feedback.csv"""
import argparse

from .store import Store


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    print(f"wrote {Store(a.db).export_feedback_csv(a.out)} rows -> {a.out}")


if __name__ == "__main__":
    main()
