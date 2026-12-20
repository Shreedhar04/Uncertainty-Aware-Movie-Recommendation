"""Build public/catalog.json from MovieLens 100K files + babu-thomas/movielens-posters (MIT), matched by movie id.
usage: python scripts/build_catalog.py ../bpmf_project/u.item ../bpmf_project/u.data movie_poster.csv"""
import csv, json, re, sys
from collections import defaultdict
G = ["unknown","Action","Adventure","Animation","Children's","Comedy","Crime","Documentary","Drama","Fantasy","Film-Noir","Horror","Musical","Mystery","Romance","Sci-Fi","Thriller","War","Western"]
item, data, post = sys.argv[1:4]
posters = {int(r[0]): r[1] for r in csv.reader(open(post, encoding="utf-8")) if len(r) > 1 and r[1].startswith("http")}
s, n = defaultdict(float), defaultdict(int)
for line in open(data):
    u, i, r, _ = line.split(); s[int(i)] += int(r); n[int(i)] += 1
art = re.compile(r"^(.*?), (The|A|An|Il|La|Le|Les|Lo|Das|Der|Die|El|Los|Las)$")
out = []
for row in csv.reader(open(item, encoding="latin-1"), delimiter="|"):
    i, t = int(row[0]), row[1].strip()
    if t.lower() == "unknown": continue
    m = re.search(r"\((\d{4})\)\s*(?:\([A-Z]{1,3}\)\s*)*$", t)
    year = int(m.group(1)) if m else None
    name = t[:m.start()].strip() if m else t
    a = art.match(re.sub(r"\s*\([^()]*\)$", "", name))
    if a and "(" not in name: name = f"{a.group(2)} {a.group(1)}"
    out.append({"id": i, "title": name, "year": year, "genres": [g for g, f in zip(G, row[5:24]) if f == "1"],
                "avg": round(s[i] / n[i], 2) if n[i] else None, "n": n[i], "poster": posters.get(i)})
json.dump(out, open("public/catalog.json", "w"), ensure_ascii=False, separators=(",", ":"))
print(len(out), "movies,", sum(1 for o in out if o["poster"]), "with posters")
