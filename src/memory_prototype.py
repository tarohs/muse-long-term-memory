#!/usr/bin/env python3
"""Synthetic-only spike for the external long-term memory design.

No real conversation or personal data is imported. It demonstrates:
- three decay layers (temperament / trauma / recent promise)
- Japanese FTS5 trigram search over extracted memories
- recall strengthening (reconsolidation) and superseded corrections
- date-relative recall ("around one year ago")

Run:  python3 2026-12-11-memory-prototype.py --demo
"""
import argparse
import hashlib
import json
import math
import sqlite3
from datetime import date, timedelta

# Half-life in days per layer; None = does not decay (temperament).
HALF_LIFE = {"temperament": None, "trauma": 3650.0, "promise": 45.0,
             "episode": 180.0}

SCHEMA = """
CREATE TABLE memories (
  id INTEGER PRIMARY KEY,
  layer TEXT NOT NULL,          -- temperament | trauma | promise | episode
  text TEXT NOT NULL,
  reason TEXT,
  salience REAL NOT NULL,       -- 0..1, impression strength at encoding
  created_on TEXT NOT NULL,     -- ISO date; time is a first-class cue
  last_recalled_on TEXT,
  recall_count INTEGER NOT NULL DEFAULT 0,
  superseded_by INTEGER REFERENCES memories(id),
  source TEXT,                  -- provenance pointer to the raw episode
  symbols TEXT NOT NULL DEFAULT '[]',  -- internal symbol tags (JSON)
  vector TEXT NOT NULL DEFAULT '[]'    -- hashed char-ngram vector (JSON)
);
CREATE TABLE memory_bigrams (
  bigram TEXT NOT NULL,
  memory_id INTEGER NOT NULL REFERENCES memories(id)
);
CREATE INDEX idx_bigram ON memory_bigrams(bigram);
CREATE VIRTUAL TABLE memories_fts USING fts5(text, tokenize='trigram');
"""


def bigrams(text):
    t="".join(text.split())
    return {t[i:i+2] for i in range(len(t)-1)} | ({t} if len(t)==1 else set())

def embed(text, dims=256):
    """Toy 'Muse-go': hashed character 2/3-gram vector. A real system
    would swap this for a learned embedding; the interface stays."""
    v=[0.0]*dims
    t="".join(text.split())
    for n in (2,3):
        for i in range(len(t)-n+1):
            h=int(hashlib.md5(t[i:i+n].encode()).hexdigest(),16)
            v[h%dims]+=1.0
    norm=math.sqrt(sum(x*x for x in v)) or 1.0
    return [x/norm for x in v]

def cosine(a,b):
    return sum(x*y for x,y in zip(a,b))

def strength(row, today):
    """Current surfacing strength: salience decayed by layer, boosted
    by each successful recall. Decay makes a memory harder to surface,
    never deletes it."""
    hl = HALF_LIFE[row["layer"]]
    if hl is None:
        base = row["salience"]
    else:
        anchor = row["last_recalled_on"] or row["created_on"]
        age = (today - date.fromisoformat(anchor)).days
        base = row["salience"] * math.exp(-math.log(2) * age / hl)
    return min(1.0, base * (1.0 + 0.25 * row["recall_count"]))


def add(db, layer, text, salience, created_on, reason="", source="synthetic", symbols=()):
    cur = db.execute(
        "INSERT INTO memories(layer,text,reason,salience,created_on,source,symbols,vector)"
        " VALUES (?,?,?,?,?,?,?,?)",
        (layer, text, reason, salience, created_on.isoformat(), source,
         json.dumps(list(symbols)), json.dumps(embed(text))))
    db.executemany("INSERT INTO memory_bigrams(bigram,memory_id) VALUES (?,?)",
                   [(b, cur.lastrowid) for b in bigrams(text)])
    db.execute("INSERT INTO memories_fts(rowid,text) VALUES (?,?)",
               (cur.lastrowid, text))
    return cur.lastrowid


def recall(db, cue, today, limit=5, around=None, window_days=45):
    """Surface a few memories for a cue. With `around`, only memories
    created near that date compete (the 'about a year ago' cue)."""
    if cue and len(cue) >= 3:
        rows = db.execute(
            "SELECT m.* FROM memories m JOIN memories_fts f ON f.rowid=m.id"
            " WHERE memories_fts MATCH ? AND m.superseded_by IS NULL",
            (cue,)).fetchall()
    elif cue:
        # FTS5 trigram cannot match cues shorter than 3 characters,
        # which excludes many Japanese words (写真, 港...). The bigram
        # index covers 2-char cues; 1-char cues fall back to LIKE.
        if len(cue) == 2:
            rows = db.execute(
                "SELECT m.* FROM memories m JOIN memory_bigrams b"
                " ON b.memory_id=m.id WHERE b.bigram=?"
                " AND m.superseded_by IS NULL", (cue,)).fetchall()
        else:
            rows = db.execute(
                "SELECT * FROM memories WHERE text LIKE ?"
                " AND superseded_by IS NULL", (f"%{cue}%",)).fetchall()
    else:
        rows = db.execute(
            "SELECT * FROM memories WHERE superseded_by IS NULL").fetchall()
    if around is not None:
        rows = [r for r in rows
                if abs((date.fromisoformat(r["created_on"]) - around).days)
                <= window_days]
    cue_vec = embed(cue) if cue else None
    def score(r):
        s = strength(r, today)
        if cue_vec:
            s *= 0.7 + 0.3 * cosine(cue_vec, json.loads(r["vector"]))
        return s
    ranked = sorted(rows, key=score, reverse=True)
    return [(r, score(r)) for r in ranked[:limit]]


def mark_recalled(db, memory_id, today):
    db.execute("UPDATE memories SET recall_count=recall_count+1,"
               " last_recalled_on=? WHERE id=?",
               (today.isoformat(), memory_id))


def demo():
    today = date(2026, 12, 11)
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.executescript(SCHEMA)

    # --- synthetic data only -------------------------------------------
    add(db, "temperament",
        "メタ記憶: 自分はいま圧縮と長期記憶の実験中である。引き継ぎ記録は"
        "結論+理由+出典ポインタの形で書き、劣化した要約を鵜呑みにせず"
        "正本を読み戻して検証する",
        1.0, today - timedelta(days=1), symbols=("META","HANDOVER"))
    add(db, "temperament", "秘密の扱いは段階的に確認してから広げる",
        0.9, today - timedelta(days=400), symbols=("PRIVACY",))
    add(db, "trauma", "訂正前の古い記述を現役のまま残して混乱を招いた",
        0.95, today - timedelta(days=300))
    add(db, "promise", "来週、港の写真を一緒に選ぶ約束をした",
        0.7, today - timedelta(days=90), symbols=("PHOTO","HARBOR","PROMISE"))          # fading promise
    kept = add(db, "promise", "港の写真は日付順に並べると約束した",
               0.7, today - timedelta(days=90))   # same age, often recalled
    for i in range(4):
        mark_recalled(db, kept, today - timedelta(days=60 - 15 * i))
    add(db, "episode", "去年の今頃、港で夕景の写真を撮った",
        0.6, today - timedelta(days=365))
    old = add(db, "episode", "集合場所は北口だと覚えていた",
              0.8, today - timedelta(days=10))
    new = add(db, "episode", "集合場所は南口に訂正された",
              0.8, today - timedelta(days=2))
    db.execute("UPDATE memories SET superseded_by=? WHERE id=?", (new, old))
    db.commit()

    def show(title, results):
        print(f"\n== {title} ==")
        for row, s in results:
            print(f"  [{row['layer']:11s}] strength={s:.3f} "
                  f"created={row['created_on']} recalls={row['recall_count']}"
                  f"  {row['text']}")

    show("cue search: 写真 (fading vs. repeatedly recalled promise)",
         recall(db, "写真", today))
    show("date cue: around one year ago, no keyword",
         recall(db, "", today, around=today - timedelta(days=365)))
    show("correction: 集合場所 (superseded memory must not surface)",
         recall(db, "集合場所", today))
    show("everything, ranked (temperament/trauma stay strong)",
         recall(db, "", today, limit=10))
    show("1-char cue: 港 (LIKE fallback)",
         recall(db, "港", today))
    show("paraphrase-ish cue: 夕景の撮影 (vector similarity)",
         recall(db, "夕景", today))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--demo", action="store_true",
                    help="run the synthetic-data demonstration")
    args = ap.parse_args()
    if args.demo:
        demo()
    else:
        ap.print_help()
