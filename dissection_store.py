"""Persisted TShark dissection results, kept in their own SQLite file next to the packet store.

``packets.sqlite``      written only by the capture process (unchanged).
``dissections.sqlite``  written by the dissection worker (an unprivileged process); the dashboard only reads it,
                        except for registering/refreshing display-filter requests.

The original captured bytes always stay in the PCAP segments; this store only holds what TShark decoded.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
import zlib
from pathlib import Path

DB_NAME = "dissections.sqlite"
HEARTBEAT_STALE_S = 8.0

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS dissected(
    packet_id INTEGER PRIMARY KEY, frame_no INTEGER, proc_gen INTEGER,
    src TEXT, dst TEXT, protocol TEXT, length INTEGER, info TEXT, rel_time TEXT,
    color TEXT, protocols TEXT, tree BLOB, sources BLOB, status TEXT, ts REAL);
CREATE TABLE IF NOT EXISTS filters(
    expr_hash TEXT PRIMARY KEY, expr TEXT NOT NULL, status TEXT NOT NULL, message TEXT,
    created REAL, last_used REAL, cursor INTEGER DEFAULT 0, caught_up INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS filter_hits(expr_hash TEXT, packet_id INTEGER, PRIMARY KEY(expr_hash, packet_id)) WITHOUT ROWID;
"""


def filter_hash(expr: str) -> str:
    return hashlib.sha1(expr.strip().encode("utf-8")).hexdigest()[:16]


def pack(obj) -> bytes:
    return zlib.compress(json.dumps(obj, separators=(",", ":")).encode("utf-8"), 3)


def unpack(blob):
    return json.loads(zlib.decompress(blob).decode("utf-8")) if blob else None


def _connect(path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(path, timeout=10, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA busy_timeout=10000")
    return con


# =============================================================================
class DissectionStoreWriter:
    """Used by the dissection worker only (thread-safe: reader threads call it concurrently)."""

    def __init__(self, directory, reset: bool = True):
        self.dir = Path(directory)
        self.path = self.dir / DB_NAME
        self.lock = threading.RLock()
        self.db = _connect(self.path)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(SCHEMA)
        if reset:
            self.reset()
        self.db.commit()

    def reset(self) -> None:
        with self.lock:
            for table in ("dissected", "filter_hits", "filters"):
                self.db.execute(f"DELETE FROM {table}")
            self.db.commit()

    def get_meta(self, key: str):
        with self.lock:
            row = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
            return row[0] if row else None

    def resume_cursor(self) -> int:
        """Last packet id that needs no re-processing (packets still waiting for their tree are redone)."""
        with self.lock:
            pend = self.db.execute("SELECT MIN(packet_id) FROM dissected WHERE status='list'").fetchone()[0]
            if pend is not None:
                return int(pend) - 1
            done = self.db.execute("SELECT MAX(packet_id) FROM dissected").fetchone()[0]
            return int(done or 0)

    def set_meta(self, **kv) -> None:
        with self.lock:
            self.db.executemany("INSERT INTO meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                                [(k, str(v)) for k, v in kv.items()])

    # ---- results -----------------------------------------------------------
    def upsert_list(self, packet_id: int, frame_no: int, gen: int, row: dict) -> None:
        with self.lock:
            self.db.execute(
                "INSERT INTO dissected(packet_id,frame_no,proc_gen,src,dst,protocol,length,info,rel_time,status,ts) "
                "VALUES(?,?,?,?,?,?,?,?,?,'list',?) ON CONFLICT(packet_id) DO UPDATE SET frame_no=excluded.frame_no, "
                "proc_gen=excluded.proc_gen, src=excluded.src, dst=excluded.dst, protocol=excluded.protocol, "
                "length=excluded.length, info=excluded.info, rel_time=excluded.rel_time",
                (packet_id, frame_no, gen, row.get("source"), row.get("destination"), row.get("protocol"),
                 row.get("length"), row.get("info"), row.get("time"), time.time()))

    def upsert_tree(self, packet_id: int, frame_no: int, gen: int, result: dict) -> None:
        with self.lock:
            self.db.execute(
                "INSERT INTO dissected(packet_id,frame_no,proc_gen,color,protocols,tree,sources,status,ts) "
                "VALUES(?,?,?,?,?,?,?,'ok',?) ON CONFLICT(packet_id) DO UPDATE SET frame_no=excluded.frame_no, "
                "proc_gen=excluded.proc_gen, color=excluded.color, protocols=excluded.protocols, tree=excluded.tree, "
                "sources=excluded.sources, status='ok'",
                (packet_id, frame_no, gen, result["color"], result["protocols"], pack(result["nodes"]),
                 pack(result["sources"]) if result["sources"] else None, time.time()))

    def mark(self, packet_id: int, status: str) -> None:
        with self.lock:
            self.db.execute("INSERT INTO dissected(packet_id,status,ts) VALUES(?,?,?) ON CONFLICT(packet_id) "
                            "DO UPDATE SET status=excluded.status", (packet_id, status, time.time()))

    def has(self, packet_id: int) -> bool:
        with self.lock:
            return self.db.execute("SELECT 1 FROM dissected WHERE packet_id=?", (packet_id,)).fetchone() is not None

    def dissected_count(self) -> int:
        with self.lock:
            return self.db.execute("SELECT COUNT(*) FROM dissected WHERE status='ok'").fetchone()[0]

    def prune(self, min_packet_id: int) -> None:
        with self.lock:
            self.db.execute("DELETE FROM dissected WHERE packet_id < ?", (min_packet_id,))
            self.db.execute("DELETE FROM filter_hits WHERE packet_id < ?", (min_packet_id,))

    def commit(self) -> None:
        with self.lock:
            self.db.commit()

    # ---- display-filter subscriptions -------------------------------------
    def filters(self, statuses=("pending", "active")) -> list[dict]:
        with self.lock:
            marks = ",".join("?" * len(statuses))
            return [dict(r) for r in self.db.execute(f"SELECT * FROM filters WHERE status IN ({marks}) ORDER BY created", statuses)]

    def set_filter(self, expr_hash: str, **cols) -> None:
        with self.lock:
            sets = ", ".join(f"{k}=?" for k in cols)
            self.db.execute(f"UPDATE filters SET {sets} WHERE expr_hash=?", [*cols.values(), expr_hash])

    def add_hit(self, expr_hash: str, packet_id: int) -> None:
        with self.lock:
            self.db.execute("INSERT OR IGNORE INTO filter_hits(expr_hash, packet_id) VALUES(?,?)", (expr_hash, packet_id))

    def drop_hits(self, expr_hash: str) -> None:
        with self.lock:
            self.db.execute("DELETE FROM filter_hits WHERE expr_hash=?", (expr_hash,))

    def close(self) -> None:
        with self.lock:
            try:
                self.db.commit()
                self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            finally:
                self.db.close()


# =============================================================================
class DissectionReader:
    """Dashboard side. Joins packet metadata (read-only attach of packets.sqlite) with TShark results."""

    def __init__(self, directory):
        self.dir = Path(directory)
        self.path = self.dir / DB_NAME
        self.packets_path = self.dir / "packets.sqlite"

    def available(self) -> bool:
        return self.path.exists()

    def _con(self, attach: bool = False) -> sqlite3.Connection:
        if not attach:
            return _connect(self.path)
        # packets.sqlite is attached only for SELECTs (mode=rw avoids creating it if it is missing; WAL readers
        # need to be able to open the -shm file).
        con = sqlite3.connect(f"{self.path.as_uri()}?mode=rw", uri=True, timeout=10, check_same_thread=False)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA busy_timeout=10000")
        con.execute("ATTACH DATABASE ? AS pk", (f"{self.packets_path.as_uri()}?mode=rw",))
        return con

    def meta(self) -> dict:
        if not self.available():
            return {}
        con = self._con()
        try:
            m = {r["key"]: r["value"] for r in con.execute("SELECT key,value FROM meta")}
        finally:
            con.close()
        hb = float(m.get("heartbeat", 0) or 0)
        m["heartbeat_age"] = time.time() - hb if hb else None
        m["alive"] = m.get("state") in ("running", "idle", "lingering") and m["heartbeat_age"] is not None and m["heartbeat_age"] <= HEARTBEAT_STALE_S
        return m

    def coverage(self) -> dict:
        con = self._con(attach=True)
        try:
            total = con.execute("SELECT COUNT(*) FROM pk.packets WHERE seg_id IS NOT NULL").fetchone()[0]
            done = con.execute("SELECT COUNT(*) FROM pk.packets p JOIN main.dissected d ON d.packet_id=p.id "
                               "WHERE d.status='ok'").fetchone()[0]
        finally:
            con.close()
        return {"retained_with_bytes": total, "dissected": done}

    def list_rows(self, where: str = "1=1", params=(), limit: int = 1000, expr_hash: str | None = None) -> list[dict]:
        """Packet-list rows (ascending id, the newest ``limit`` of the matches), TShark columns when available."""
        extra, extra_params = "", []
        if expr_hash:
            extra = " AND p.id IN (SELECT packet_id FROM main.filter_hits WHERE expr_hash = ?)"
            extra_params = [expr_hash]
        sql = ("SELECT * FROM (SELECT p.id, p.ts, p.wirelen, p.caplen, p.src_ip, p.dst_ip, p.src_port, p.dst_port, "
               "p.proto, p.app_proto, p.info AS scapy_info, p.flow_uid, p.direction, p.seg_id IS NOT NULL AS has_raw, "
               "f.state AS flow_state, f.label AS flow_label, f.attack_probability AS flow_prob, "
               "d.src AS d_src, d.dst AS d_dst, d.protocol AS d_proto, d.length AS d_len, d.info AS d_info, "
               "d.color AS d_color, d.status AS d_status, d.frame_no AS d_frame "
               "FROM pk.packets p LEFT JOIN pk.flows f ON f.flow_uid = p.flow_uid "
               "LEFT JOIN main.dissected d ON d.packet_id = p.id "
               f"WHERE {where}{extra} ORDER BY p.id DESC LIMIT ?) ORDER BY id ASC")
        con = self._con(attach=True)
        try:
            return [dict(r) for r in con.execute(sql, [*params, *extra_params, int(limit)]).fetchall()]
        finally:
            con.close()

    def get_detail(self, packet_id: int) -> dict | None:
        con = self._con()
        try:
            r = con.execute("SELECT * FROM dissected WHERE packet_id=?", (int(packet_id),)).fetchone()
        finally:
            con.close()
        if r is None:
            return None
        out = dict(r)
        out["nodes"] = unpack(out.pop("tree"))
        out["extra_sources"] = unpack(out.pop("sources")) or []
        return out

    # ---- filters -----------------------------------------------------------
    def request_filter(self, expr: str) -> dict:
        """Register (or refresh) a TShark display-filter request. Returns the current record."""
        expr = expr.strip()
        h = filter_hash(expr)
        con = self._con()
        try:
            row = con.execute("SELECT * FROM filters WHERE expr_hash=?", (h,)).fetchone()
            now = time.time()
            if row is None or row["status"] == "expired":
                con.execute("INSERT INTO filters(expr_hash,expr,status,created,last_used) VALUES(?,?, 'pending',?,?) "
                            "ON CONFLICT(expr_hash) DO UPDATE SET status='pending', message=NULL, last_used=excluded.last_used, "
                            "cursor=0, caught_up=0", (h, expr, now, now))
            elif now - (row["last_used"] or 0) > 20:
                con.execute("UPDATE filters SET last_used=? WHERE expr_hash=?", (now, h))
            con.commit()
            return dict(con.execute("SELECT * FROM filters WHERE expr_hash=?", (h,)).fetchone())
        finally:
            con.close()
