from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta

import numpy as np

from . import config


def connect() -> sqlite3.Connection:
    con = sqlite3.connect(config.DB_PATH)
    con.execute("PRAGMA journal_mode=WAL;")
    con.execute("PRAGMA synchronous=NORMAL;")
    return con


def init_schema(con: sqlite3.Connection) -> None:
    con.execute(
        """CREATE TABLE IF NOT EXISTS cats(
        cat_id INTEGER PRIMARY KEY,
        name TEXT,
        rep_path TEXT,
        centroid BLOB
    )"""
    )
    con.execute(
        """CREATE TABLE IF NOT EXISTS cat_embeddings(
        id INTEGER PRIMARY KEY,
        cat_id INTEGER,
        emb BLOB
    )"""
    )
    con.execute(
        """CREATE TABLE IF NOT EXISTS sightings(
        id INTEGER PRIMARY KEY,
        ts TEXT,
        cat_id INTEGER,
        conf REAL,
        image_path TEXT
    )"""
    )
    con.execute("CREATE INDEX IF NOT EXISTS idx_s_ts ON sightings(ts)")
    con.execute("CREATE INDEX IF NOT EXISTS idx_emb_c ON cat_embeddings(cat_id)")
    con.commit()


def timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def record_sighting(
    con: sqlite3.Connection, cat_id: int, conf: float, path: str
) -> None:
    con.execute(
        "INSERT INTO sightings(ts,cat_id,conf,image_path) VALUES(?,?,?,?)",
        (timestamp(), cat_id, float(conf), path),
    )
    con.commit()


def create_cat(con: sqlite3.Connection, rep_path: str | None = None) -> int:
    cur = con.cursor()
    cur.execute("INSERT INTO cats(name,rep_path) VALUES(NULL, ?)", (rep_path,))
    con.commit()
    return int(cur.lastrowid)


def get_name(con: sqlite3.Connection, cat_id: int) -> str:
    row = con.execute("SELECT name FROM cats WHERE cat_id=?", (cat_id,)).fetchone()
    return row[0] if row and row[0] else f"Cat {cat_id}"


def last_seen_recent(con: sqlite3.Connection, cat_id: int) -> bool:
    row = con.execute(
        "SELECT ts FROM sightings WHERE cat_id=? ORDER BY ts DESC LIMIT 1", (cat_id,)
    ).fetchone()
    if not row:
        return False
    try:
        seen_at = datetime.strptime(row[0], "%Y-%m-%d_%H-%M-%S")
    except Exception:
        return False
    return (datetime.now() - seen_at) <= timedelta(minutes=config.RECENT_MIN)


def get_centroid(con: sqlite3.Connection, cat_id: int) -> np.ndarray | None:
    row = con.execute(
        "SELECT centroid FROM cats WHERE cat_id=?", (cat_id,)
    ).fetchone()
    if row and row[0]:
        vec = np.frombuffer(row[0], dtype=np.float32)
        return vec if vec.size == config.EMBED_DIM else None
    rows = con.execute(
        "SELECT emb FROM cat_embeddings WHERE cat_id=?", (cat_id,)
    ).fetchall()
    if not rows:
        return None
    matrix = np.vstack(
        [np.frombuffer(x[0], dtype=np.float32) for x in rows if x[0] is not None]
    )
    vec = matrix.mean(axis=0)
    vec /= np.linalg.norm(vec) + 1e-8
    con.execute("UPDATE cats SET centroid=? WHERE cat_id=?", (vec.tobytes(), cat_id))
    con.commit()
    return vec


def update_centroid(con: sqlite3.Connection, cat_id: int, emb: np.ndarray) -> None:
    row = con.execute(
        "SELECT centroid FROM cats WHERE cat_id=?", (cat_id,)
    ).fetchone()
    if row and row[0]:
        centroid = np.frombuffer(row[0], dtype=np.float32)
        if centroid.size == config.EMBED_DIM:
            centroid = (1 - config.EMA_ALPHA) * centroid + config.EMA_ALPHA * emb
            centroid /= np.linalg.norm(centroid) + 1e-8
            con.execute(
                "UPDATE cats SET centroid=? WHERE cat_id=?",
                (centroid.tobytes(), cat_id),
            )
            con.commit()
            return
    con.execute(
        "UPDATE cats SET centroid=? WHERE cat_id=?", (emb.tobytes(), cat_id)
    )
    con.commit()


__all__ = [
    "connect",
    "init_schema",
    "timestamp",
    "record_sighting",
    "create_cat",
    "get_name",
    "last_seen_recent",
    "get_centroid",
    "update_centroid",
]
