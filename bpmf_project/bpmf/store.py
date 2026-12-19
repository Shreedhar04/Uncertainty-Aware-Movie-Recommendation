"""SQLite store: app users (stored mode), their ratings and the feedback log."""
from __future__ import annotations

import csv
import sqlite3
import threading
import time
from pathlib import Path

FIRST_USER_ID = 1_000_000          # stored users get ids above any MovieLens id


def coerce_id(x):
    return int(x) if isinstance(x, str) and x.lstrip("-").isdigit() else x


class Store:
    def __init__(self, path=":memory:"):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        with self.lock, self.db:
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, created_at REAL, label TEXT);
                CREATE TABLE IF NOT EXISTS ratings(user_id INTEGER, item TEXT, rating REAL, ts REAL,
                                                   PRIMARY KEY(user_id, item));
                CREATE TABLE IF NOT EXISTS feedback(id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, user TEXT,
                    item TEXT, event TEXT, rating REAL, strategy TEXT, explore INTEGER, slot INTEGER,
                    request_id TEXT);
            """)

    # ---- users / ratings
    def create_user(self, label=None):
        with self.lock, self.db:
            cur = self.db.execute("SELECT MAX(id) FROM users")
            uid = max(FIRST_USER_ID, (cur.fetchone()[0] or 0) + 1)
            self.db.execute("INSERT INTO users(id, created_at, label) VALUES (?,?,?)", (uid, time.time(), label))
        return uid

    def user_exists(self, uid):
        with self.lock:
            return self.db.execute("SELECT 1 FROM users WHERE id=?", (uid,)).fetchone() is not None

    def upsert_rating(self, uid, item, rating):
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO ratings(user_id,item,rating,ts) VALUES (?,?,?,?)",
                            (uid, str(item), float(rating), time.time()))

    def ratings(self, uid):
        with self.lock:
            rows = self.db.execute("SELECT item, rating FROM ratings WHERE user_id=? ORDER BY ts", (uid,)).fetchall()
        return [(coerce_id(i), r) for i, r in rows]

    def all_ratings(self):
        with self.lock:
            rows = self.db.execute("SELECT user_id, item, rating FROM ratings").fetchall()
        return [(u, coerce_id(i), r) for u, i, r in rows]

    # ---- feedback
    def log_feedback(self, user, item, event, rating=None, strategy=None, explore=None, slot=None, request_id=None):
        with self.lock, self.db:
            self.db.execute(
                "INSERT INTO feedback(ts,user,item,event,rating,strategy,explore,slot,request_id) VALUES (?,?,?,?,?,?,?,?,?)",
                (time.time(), str(user), str(item), event, rating, strategy,
                 None if explore is None else int(explore), slot, request_id))

    def export_feedback_csv(self, out):
        with self.lock:
            cur = self.db.execute("SELECT ts,user,item,event,rating,strategy,explore,slot,request_id FROM feedback ORDER BY id")
            rows, cols = cur.fetchall(), [c[0] for c in cur.description]
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(cols)
            w.writerows(rows)
        return len(rows)
