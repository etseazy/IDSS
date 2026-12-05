"""Bounded packet storage: SQLite metadata + rotating PCAP segments for raw frames.

Layout under ``<dir>/``::

    packets.sqlite          packet + flow metadata (WAL mode, one writer, many readers)
    segments/seg_NNNNNN.pcap   raw frames (classic libpcap format, µs timestamps)
    capture.lock            advisory lock: at most one capture process per store

The capture process uses ``PacketStoreWriter`` (single writer thread). The dashboard
uses ``PacketReader`` which only reads. Packet metadata (SQLite) is separate from the
optional raw bytes (PCAP segments), so metadata-only retention is possible.

No ML model and no flow-feature schema are involved here (Component A).
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import struct
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

try:  # advisory lock to prevent duplicate capture sessions (macOS / Linux)
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None

DB_NAME = "packets.sqlite"
LOCK_NAME = "capture.lock"
PCAP_MAGIC = 0xA1B2C3D4
PCAP_SNAPLEN = 262144
HEARTBEAT_STALE_S = 6.0

PAYLOAD_MODES = ("full", "headers", "metadata")


@dataclass
class RetentionConfig:
    """Bounds on what the store keeps (all enforced, nothing is unlimited)."""
    max_packets: int = 50_000        # retained packet rows (and therefore raw frames)
    max_flows: int = 20_000          # retained flow rows
    payload_mode: str = "full"       # full | headers | metadata
    payload_bytes: int = 1500        # per-packet payload cap in "full" mode
    segment_packets: int = 5_000     # packets per PCAP segment file
    queue_size: int = 20_000         # in-memory queue between capture thread and writer

    def validate(self) -> "RetentionConfig":
        if self.payload_mode not in PAYLOAD_MODES:
            raise ValueError(f"payload_mode must be one of {PAYLOAD_MODES}")
        for name in ("max_packets", "max_flows", "segment_packets", "queue_size"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be >= 1")
        if self.payload_bytes < 0:
            raise ValueError("payload_bytes must be >= 0")
        return self


SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS packets(
    id INTEGER PRIMARY KEY,
    ts REAL NOT NULL, caplen INTEGER, wirelen INTEGER, linktype INTEGER,
    seg_id INTEGER, seg_off INTEGER,
    eth_src TEXT, eth_dst TEXT, ethertype INTEGER,
    ip_ver INTEGER, src_ip TEXT, dst_ip TEXT, ttl INTEGER,
    src_port INTEGER, dst_port INTEGER,
    proto TEXT, app_proto TEXT, tcp_flags TEXT, info TEXT,
    flow_uid INTEGER, direction TEXT);
CREATE INDEX IF NOT EXISTS idx_packets_flow ON packets(flow_uid);
CREATE INDEX IF NOT EXISTS idx_packets_proto ON packets(proto);
CREATE TABLE IF NOT EXISTS flows(
    flow_uid INTEGER PRIMARY KEY, flow_key TEXT, generation INTEGER, proto TEXT,
    src_ip TEXT, src_port INTEGER, dst_ip TEXT, dst_port INTEGER,
    first_ts REAL, last_ts REAL, fwd_packets INTEGER, bwd_packets INTEGER,
    state TEXT, attack_probability REAL, prediction INTEGER, label TEXT,
    scored_ts REAL, threshold REAL, note TEXT);
CREATE INDEX IF NOT EXISTS idx_flows_label ON flows(label);
CREATE INDEX IF NOT EXISTS idx_flows_key ON flows(flow_key);
"""

PACKET_COLS = ("id", "ts", "caplen", "wirelen", "linktype", "seg_id", "seg_off", "eth_src", "eth_dst",
               "ethertype", "ip_ver", "src_ip", "dst_ip", "ttl", "src_port", "dst_port", "proto",
               "app_proto", "tcp_flags", "info", "flow_uid", "direction")
FLOW_COLS = ("flow_uid", "flow_key", "generation", "proto", "src_ip", "src_port", "dst_ip", "dst_port",
             "first_ts", "last_ts", "fwd_packets", "bwd_packets")


def _hand_back_ownership(path: Path) -> None:
    """If capture runs under sudo, give the store back to the invoking user so the
    (unprivileged) dashboard can read the WAL database and clean up files."""
    try:
        if os.geteuid() == 0 and os.environ.get("SUDO_UID"):
            os.chown(path, int(os.environ["SUDO_UID"]), int(os.environ.get("SUDO_GID", -1)))
        if path.is_file() and path.name.startswith(DB_NAME):
            os.chmod(path, 0o666)  # WAL readers need write access to -shm
    except (OSError, AttributeError, ValueError):
        pass


def pcap_global_header(linktype: int) -> bytes:
    return struct.pack("<IHHiIII", PCAP_MAGIC, 2, 4, 0, 0, PCAP_SNAPLEN, int(linktype))


def pcap_record(ts: float, caplen_data: bytes, origlen: int) -> bytes:
    sec = int(ts)
    usec = int(round((ts - sec) * 1_000_000))
    if usec >= 1_000_000:
        sec, usec = sec + 1, usec - 1_000_000
    return struct.pack("<IIII", sec, usec, len(caplen_data), max(int(origlen), len(caplen_data))) + caplen_data


# =============================================================================
# Writer
# =============================================================================
class StoreLockedError(RuntimeError):
    """Another capture process already owns this packet store."""


class PacketStoreWriter:
    """Single-writer store. Not thread-safe: call from one thread only."""

    def __init__(self, directory, retention: RetentionConfig | None = None):
        self.dir = Path(directory)
        self.ret = (retention or RetentionConfig()).validate()
        self.dir.mkdir(parents=True, exist_ok=True)
        self.seg_dir = self.dir / "segments"
        self._lock_fh = self._acquire_lock()
        # A new capture session starts from an empty store (mirrors the CSV, which is rewritten at start).
        shutil.rmtree(self.seg_dir, ignore_errors=True)
        self.seg_dir.mkdir(exist_ok=True)
        for suffix in ("", "-wal", "-shm"):
            try:
                (self.dir / (DB_NAME + suffix)).unlink()
            except FileNotFoundError:
                pass
        self.db = sqlite3.connect(self.dir / DB_NAME, check_same_thread=False, isolation_level=None)
        _hand_back_ownership(self.dir); _hand_back_ownership(self.dir / DB_NAME)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(SCHEMA)
        for suffix in ("", "-wal", "-shm"):
            _hand_back_ownership(self.dir / (DB_NAME + suffix))
        _hand_back_ownership(self.seg_dir)
        self.session_id = int(time.time() * 1000)
        self._seg_id = 0
        self._seg_fh = None
        self._seg_count = 0
        self._seg_linktype = None
        self._max_id = 0
        self.stored_total = 0
        self.set_meta(session_id=self.session_id, started_ts=time.time(), status="running",
                      heartbeat=time.time(), retention=json.dumps(asdict(self.ret)), pid=os.getpid())

    # ------------------------------------------------------------------ lock / meta
    def _acquire_lock(self):
        fh = open(self.dir / LOCK_NAME, "a+")
        if fcntl is not None:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                fh.close()
                raise StoreLockedError(
                    f"Another capture process is already writing to {self.dir}. "
                    "Stop it first (only one capture session per packet store).") from None
        fh.seek(0); fh.truncate(); fh.write(str(os.getpid())); fh.flush()
        _hand_back_ownership(self.dir / LOCK_NAME)
        return fh

    def set_meta(self, **kv) -> None:
        self.db.executemany("INSERT INTO meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                            [(k, str(v)) for k, v in kv.items()])

    # ------------------------------------------------------------------ segments
    def _open_segment(self, linktype: int) -> None:
        self._close_segment()
        self._seg_id += 1
        path = self.seg_dir / f"seg_{self._seg_id:06d}.pcap"
        self._seg_fh = open(path, "wb")
        self._seg_fh.write(pcap_global_header(linktype))
        self._seg_count, self._seg_linktype = 0, linktype
        _hand_back_ownership(path)

    def _close_segment(self) -> None:
        if self._seg_fh is not None:
            self._seg_fh.flush(); self._seg_fh.close(); self._seg_fh = None

    def _append_raw(self, ts: float, raw: bytes, wirelen: int, linktype: int):
        if (self._seg_fh is None or self._seg_count >= self.ret.segment_packets
                or linktype != self._seg_linktype):
            self._open_segment(linktype)
        off = self._seg_fh.tell()
        self._seg_fh.write(pcap_record(ts, raw, wirelen))
        self._seg_count += 1
        return self._seg_id, off

    # ------------------------------------------------------------------ writing
    def write_batch(self, events: Iterable[dict]) -> None:
        """events: {'t':'pkt','meta':{..},'raw':bytes|None,'flow':{..}|None} or {'t':'flow','flow':{..},'verdict':{..}}"""
        db = self.db
        db.execute("BEGIN")
        try:
            for ev in events:
                if ev["t"] == "pkt":
                    self._write_packet(ev)
                elif ev["t"] == "flow":
                    self._upsert_flow(ev["flow"], ev.get("verdict"))
            if self._seg_fh is not None:
                self._seg_fh.flush()  # raw bytes must be on disk before rows that point at them are visible
            db.execute("COMMIT")
        except Exception:
            db.execute("ROLLBACK")
            raise
        self._enforce_retention()

    def _write_packet(self, ev: dict) -> None:
        m = dict(ev["meta"])
        raw = ev.get("raw")
        m["seg_id"] = m["seg_off"] = None
        if raw is not None and m.get("linktype") is not None and self.ret.payload_mode != "metadata":
            m["seg_id"], m["seg_off"] = self._append_raw(m["ts"], raw, m.get("wirelen") or len(raw), m["linktype"])
            m["caplen"] = len(raw)
        flow = ev.get("flow")
        m["flow_uid"] = flow["flow_uid"] if flow else None
        m["direction"] = flow.get("direction") if flow else None
        self.db.execute(f"INSERT OR REPLACE INTO packets({','.join(PACKET_COLS)}) VALUES({','.join('?' * len(PACKET_COLS))})",
                        [m.get(c) for c in PACKET_COLS])
        self._max_id = max(self._max_id, int(m["id"]))
        self.stored_total += 1
        if flow:
            self._upsert_flow(flow, None)

    def _upsert_flow(self, flow: dict, verdict: dict | None) -> None:
        cols = list(FLOW_COLS)
        vals = [flow.get(c) for c in cols]
        sets = ", ".join(f"{c}=excluded.{c}" for c in cols[1:] if c not in ("flow_key", "generation", "proto"))
        self.db.execute(f"INSERT INTO flows({','.join(cols)},state) VALUES({','.join('?' * len(cols))},'open') "
                        f"ON CONFLICT(flow_uid) DO UPDATE SET {sets}", vals)
        if verdict:
            self.db.execute(
                "UPDATE flows SET state=?, attack_probability=?, prediction=?, label=?, scored_ts=?, threshold=?, note=? "
                "WHERE flow_uid=?",
                [verdict["state"], verdict.get("prob"), verdict.get("pred"), verdict.get("label"),
                 verdict.get("scored_ts", time.time()), verdict.get("threshold"), verdict.get("note"), flow["flow_uid"]])

    # ------------------------------------------------------------------ retention
    def _enforce_retention(self) -> None:
        db, ret = self.db, self.ret
        cutoff = self._max_id - ret.max_packets
        if cutoff > 0:
            db.execute("DELETE FROM packets WHERE id <= ?", (cutoff,))
            live_segs = {r[0] for r in db.execute("SELECT DISTINCT seg_id FROM packets WHERE seg_id IS NOT NULL")}
            for path in self.seg_dir.glob("seg_*.pcap"):
                seg = int(path.stem.split("_")[1])
                if seg not in live_segs and seg != self._seg_id:
                    try:
                        path.unlink()
                    except OSError:
                        pass
        row = db.execute("SELECT MAX(flow_uid) FROM flows").fetchone()
        if row and row[0] and row[0] > ret.max_flows:
            db.execute("DELETE FROM flows WHERE flow_uid <= ? AND state != 'open' "
                       "AND flow_uid NOT IN (SELECT DISTINCT flow_uid FROM packets WHERE flow_uid IS NOT NULL)",
                       (row[0] - ret.max_flows,))

    # ------------------------------------------------------------------ shutdown
    def close(self, status: str = "stopped") -> None:
        try:
            self.set_meta(status=status, heartbeat=time.time())
            self._close_segment()
            try:
                self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.Error:
                pass
            self.db.close()
        finally:
            if self._lock_fh is not None:
                try:
                    if fcntl is not None:
                        fcntl.flock(self._lock_fh, fcntl.LOCK_UN)
                finally:
                    self._lock_fh.close(); self._lock_fh = None


# =============================================================================
# Reader
# =============================================================================
class PacketReader:
    """Read-only access for the dashboard. Never writes, never captures."""

    def __init__(self, directory):
        self.dir = Path(directory)
        self.db_path = self.dir / DB_NAME
        self.seg_dir = self.dir / "segments"

    def available(self) -> bool:
        return self.db_path.exists()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path, timeout=5)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA query_only=ON")
        return con

    def _rows(self, sql: str, params=()) -> list[dict]:
        con = self._connect()
        try:
            return [dict(r) for r in con.execute(sql, params).fetchall()]
        finally:
            con.close()

    def _scalar(self, sql: str, params=()):
        con = self._connect()
        try:
            row = con.execute(sql, params).fetchone()
            return row[0] if row else None
        finally:
            con.close()

    # ------------------------------------------------------------------ status
    def status(self) -> dict:
        meta = {r["key"]: r["value"] for r in self._rows("SELECT key,value FROM meta")}
        hb = float(meta.get("heartbeat", 0) or 0)
        age = time.time() - hb if hb else None
        running = meta.get("status") == "running"
        meta["heartbeat_age"] = age
        meta["alive"] = bool(running and age is not None and age <= HEARTBEAT_STALE_S)
        meta["retained_packets"] = self.count_packets()
        meta["retained_flows"] = int(self._scalar("SELECT COUNT(*) FROM flows") or 0)
        return meta

    def first_ts(self) -> float | None:
        v = self._scalar("SELECT MIN(ts) FROM packets")
        return float(v) if v is not None else None

    def count_packets(self) -> int:
        return int(self._scalar("SELECT COUNT(*) FROM packets") or 0)

    def max_id(self) -> int:
        return int(self._scalar("SELECT MAX(id) FROM packets") or 0)

    # ------------------------------------------------------------------ packets
    _SELECT = ("SELECT p.*, f.state AS flow_state, f.label AS flow_label, f.attack_probability AS flow_prob "
               "FROM packets p LEFT JOIN flows f ON f.flow_uid = p.flow_uid")

    def query_packets(self, where: str = "1=1", params=(), limit: int = 500, newest_first: bool = True) -> list[dict]:
        order = "DESC" if newest_first else "ASC"
        return self._rows(f"{self._SELECT} WHERE {where} ORDER BY p.id {order} LIMIT ?", [*params, int(limit)])

    def count_matching(self, where: str = "1=1", params=()) -> int:
        return int(self._scalar("SELECT COUNT(*) FROM packets p LEFT JOIN flows f ON f.flow_uid = p.flow_uid "
                                f"WHERE {where}", params) or 0)

    def get_packet(self, packet_id: int) -> dict | None:
        rows = self._rows(f"{self._SELECT} WHERE p.id = ?", (int(packet_id),))
        return rows[0] if rows else None

    def protocol_counts(self) -> list[dict]:
        return self._rows("SELECT COALESCE(app_proto, proto, 'OTHER') AS protocol, COUNT(*) AS packets "
                          "FROM packets GROUP BY 1 ORDER BY 2 DESC")

    # ------------------------------------------------------------------ flows
    def get_flow(self, flow_uid: int) -> dict | None:
        rows = self._rows("SELECT f.*, (SELECT COUNT(*) FROM packets p WHERE p.flow_uid=f.flow_uid) AS retained_packets "
                          "FROM flows f WHERE f.flow_uid = ?", (int(flow_uid),))
        return rows[0] if rows else None

    def flow_state_counts(self) -> dict:
        """{'ATTACK': n, 'BENIGN': n, 'open': n, 'unscored': n, 'error': n} for retained flows."""
        rows = self._rows("SELECT COALESCE(label, state) AS k, COUNT(*) AS n FROM flows GROUP BY 1")
        return {r["k"]: r["n"] for r in rows}

    def recent_flows(self, limit: int = 100, suspicious_only: bool = False) -> list[dict]:
        where = "WHERE f.label = 'ATTACK'" if suspicious_only else ""
        return self._rows("SELECT f.*, (SELECT COUNT(*) FROM packets p WHERE p.flow_uid=f.flow_uid) AS retained_packets "
                          f"FROM flows f {where} ORDER BY f.flow_uid DESC LIMIT ?", (int(limit),))

    def flow_packets(self, flow_uid: int, limit: int = 5000) -> list[dict]:
        return self.query_packets("p.flow_uid = ?", (int(flow_uid),), limit=limit, newest_first=False)

    def same_tuple_flows(self, flow_key: str) -> list[dict]:
        return self._rows("SELECT flow_uid, generation, state, label, attack_probability, first_ts, last_ts "
                          "FROM flows WHERE flow_key = ? ORDER BY flow_uid", (flow_key,))

    # ------------------------------------------------------------------ raw bytes / PCAP
    def _segment_path(self, seg_id: int) -> Path:
        return self.seg_dir / f"seg_{int(seg_id):06d}.pcap"

    def _read_record(self, fh, off: int):
        fh.seek(off)
        hdr = fh.read(16)
        if len(hdr) < 16:
            return None
        sec, usec, caplen, origlen = struct.unpack("<IIII", hdr)
        data = fh.read(caplen)
        if len(data) < caplen:
            return None
        return {"hdr": hdr, "ts_sec": sec, "ts_usec": usec, "caplen": caplen, "origlen": origlen, "data": data}

    def get_raw(self, packet_id: int) -> dict | None:
        """Raw record for a packet or None (metadata-only retention, evicted, or unreadable)."""
        pkt = self.get_packet(packet_id)
        if not pkt or pkt["seg_id"] is None:
            return None
        try:
            with open(self._segment_path(pkt["seg_id"]), "rb") as fh:
                rec = self._read_record(fh, pkt["seg_off"])
        except OSError:
            return None
        if rec:
            rec["linktype"] = pkt["linktype"]
        return rec

    def export_pcap(self, packet_ids: list[int]) -> tuple[bytes, int, int]:
        """Build a PCAP from stored raw records (copied byte-for-byte, never re-synthesised).

        Returns (pcap_bytes, written, skipped). Packets without raw bytes (metadata-only,
        evicted segment) or with a different link type than the first exported packet are skipped.
        """
        if not packet_ids:
            return pcap_global_header(1), 0, 0
        marks = ",".join("?" * len(packet_ids))
        rows = self._rows(f"SELECT id, seg_id, seg_off, linktype FROM packets WHERE id IN ({marks}) ORDER BY id",
                          [int(i) for i in packet_ids])
        chosen_link, out, written = None, [], 0
        by_seg: dict[int, list[dict]] = {}
        for r in rows:
            if r["seg_id"] is not None:
                by_seg.setdefault(r["seg_id"], []).append(r)
        records = []
        for seg_id, items in by_seg.items():
            try:
                with open(self._segment_path(seg_id), "rb") as fh:
                    for r in items:
                        rec = self._read_record(fh, r["seg_off"])
                        if rec:
                            records.append((r["id"], r["linktype"], rec))
            except OSError:
                continue
        records.sort(key=lambda x: x[0])
        for _pid, link, rec in records:
            if chosen_link is None:
                chosen_link = link
            if link != chosen_link:
                continue
            out.append(rec["hdr"] + rec["data"]); written += 1
        data = pcap_global_header(chosen_link if chosen_link is not None else 1) + b"".join(out)
        return data, written, len(packet_ids) - written

    def ids_after(self, last_id: int, limit: int = 200) -> list[dict]:
        """Next retained packets after ``last_id`` (id + whether raw bytes exist), oldest first."""
        return self._rows("SELECT id, linktype, (seg_id IS NOT NULL) AS has_raw FROM packets "
                          "WHERE id > ? ORDER BY id LIMIT ?", (int(last_id), int(limit)))

    def read_records(self, packet_ids: list[int]) -> dict[int, dict]:
        """Raw stored records by packet id ({'hdr','data','linktype'}); ids without readable bytes are absent."""
        if not packet_ids:
            return {}
        marks = ",".join("?" * len(packet_ids))
        rows = self._rows(f"SELECT id, seg_id, seg_off, linktype FROM packets WHERE id IN ({marks}) AND seg_id IS NOT NULL",
                          [int(i) for i in packet_ids])
        out: dict[int, dict] = {}
        by_seg: dict[int, list[dict]] = {}
        for r in rows:
            by_seg.setdefault(r["seg_id"], []).append(r)
        for seg_id, items in by_seg.items():
            try:
                with open(self._segment_path(seg_id), "rb") as fh:
                    for r in items:
                        rec = self._read_record(fh, r["seg_off"])
                        if rec:
                            out[r["id"]] = {"hdr": rec["hdr"], "data": rec["data"], "linktype": r["linktype"],
                                            "origlen": rec["origlen"]}
            except OSError:
                continue
        return out

    def all_packet_ids(self) -> list[int]:
        return [r["id"] for r in self._rows("SELECT id FROM packets WHERE seg_id IS NOT NULL ORDER BY id")]
