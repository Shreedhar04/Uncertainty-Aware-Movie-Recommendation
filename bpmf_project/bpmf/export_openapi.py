"""Write the OpenAPI spec for the frontend developer:  python -m bpmf.export_openapi --out openapi.json"""
import argparse
import json

from .serve import create_app
from .config import Settings


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="openapi.json")
    a = ap.parse_args(argv)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(create_app(settings=Settings()).openapi(), f, indent=2)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
