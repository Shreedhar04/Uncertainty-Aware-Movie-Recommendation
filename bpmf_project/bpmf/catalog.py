"""Item metadata (titles, genres). Optional: the API works without it."""
from __future__ import annotations

import csv
from pathlib import Path

ML100K_GENRES = ["unknown", "Action", "Adventure", "Animation", "Children's", "Comedy", "Crime", "Documentary",
                 "Drama", "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi",
                 "Thriller", "War", "Western"]


class Catalog:
    def __init__(self, titles=None, genres=None):
        self.titles = titles or {}
        self.genres = genres or {}

    def __len__(self): return len(self.titles)

    @classmethod
    def from_movielens_item(cls, path):
        """MovieLens 100K `u.item`: id|title|release|video|url|19 genre flags (latin-1 encoded)."""
        titles, genres = {}, {}
        with open(path, encoding="latin-1", newline="") as f:
            for row in csv.reader(f, delimiter="|"):
                if len(row) < 5:
                    continue
                i = int(row[0])
                titles[i] = row[1].strip()
                flags = row[5:5 + len(ML100K_GENRES)]
                genres[i] = [g for g, v in zip(ML100K_GENRES, flags) if v.strip() == "1"]
        return cls(titles, genres)

    @classmethod
    def from_csv(cls, path):
        """csv with columns item,title,genres (genres separated by '|')."""
        titles, genres = {}, {}
        with open(path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                k = row["item"]
                k = int(k) if k.lstrip("-").isdigit() else k
                titles[k] = row.get("title", "")
                genres[k] = [g for g in (row.get("genres") or "").split("|") if g]
        return cls(titles, genres)

    @classmethod
    def load(cls, path):
        if not path or not Path(path).exists():
            return cls()
        return cls.from_csv(path) if str(path).lower().endswith(".csv") else cls.from_movielens_item(path)

    def info(self, item):
        for key in (item, str(item)):
            if key in self.titles:
                return {"title": self.titles[key], "genres": list(self.genres.get(key, []))}
        if isinstance(item, str) and item.isdigit() and int(item) in self.titles:
            return {"title": self.titles[int(item)], "genres": list(self.genres.get(int(item), []))}
        return {"title": None, "genres": []}
