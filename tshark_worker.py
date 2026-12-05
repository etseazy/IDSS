"""Dissection worker: turns stored packets into TShark (Wireshark-engine) dissections, in the background.

Why a separate, unprivileged process?  The capture process (Scapy, usually root) must never be blocked by or
exposed to TShark's dissectors, and the Streamlit dashboard must never run TShark per rerun. The worker

* reads the original captured records from the packet store (the PCAP segments written by the capture process),
* streams them, in order, into ONE long-lived ``tshark -T pdml`` process and ONE ``tshark -T psml`` process
  (state such as TCP streams, relative sequence numbers and reassembly therefore continues exactly as in a live
  Wireshark capture),
* stores each decoded packet once (``dissections.sqlite``); already-dissected packets are never re-processed,
* evaluates user display filters with TShark itself (``-Y``) in additional long-lived processes, replaying the
  retained history first so the result equals what Wireshark would show for the same capture.

Run:  python tshark_worker.py --packet-dir live_ids/packets          # follow until capture stops (Ctrl+C to quit)
      python tshark_worker.py --packet-dir live_ids/packets --once   # dissect what is stored, then exit
It is also started automatically by ``live_ids.py --dissect`` (as the invoking user when run under sudo).
The capture process and flow IDS work identically whether or not this worker (or TShark) exists.
"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from dissection_store import DissectionStoreWriter, filter_hash
from packet_store import PacketReader, pcap_global_header
from tshark_dissector import (StreamDied, TSharkInfo, TSharkStream, TSharkUnavailable, convert_pdml_packet,
                              convert_psml_packet, find_tshark, validate_display_filter)

LOG_NAME = "tshark_worker.log"


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class _Feeder:
    """TShark stream(s) that all receive the same PCAP byte stream. Frame numbers <-> packet ids."""

    def __init__(self, worker: "DissectionWorker", kind: str, linktype: int, expr: str | None = None):
        self.worker, self.kind, self.linktype, self.expr = worker, kind, linktype, expr
        self.gen = worker.next_gen()
        self.fed_ids: list[int] = []
        self.frames: dict[int, bytes] = {}
        self.pdml_seen = self.psml_seen = 0
        info = worker.info
        if kind == "main":
            self.streams = [TSharkStream(info, "pdml", on_element=self._on_pdml, name="pdml"),
                            TSharkStream(info, "psml", on_element=self._on_psml, name="psml")]
        else:
            self.streams = [TSharkStream(info, "lines", on_line=self._on_line, display_filter=expr, name="filter")]
        header = pcap_global_header(linktype)
        for s in self.streams:
            s.feed(header)

    # ---- callbacks (reader threads) ----------------------------------------
    def _on_pdml(self, el, columns):
        if el.tag != "packet":
            return
        self.pdml_seen += 1
        n = self.pdml_seen
        pid = self.fed_ids[n - 1]
        try:
            result = convert_pdml_packet(el, self.frames.pop(n, None))
            if result["frame_no"] not in (None, n):
                self.worker.errors += 1
                self.worker.log(f"frame number mismatch: expected {n}, TShark says {result['frame_no']}")
            self.worker.store.upsert_tree(pid, n, self.gen, result)
        except Exception as exc:
            self.worker.errors += 1
            self.worker.log(f"PDML conversion failed for packet {pid}: {type(exc).__name__}: {exc}")
            self.worker.store.mark(pid, "error")

    def _on_psml(self, el, columns):
        if el.tag != "packet":
            return
        self.psml_seen += 1
        n = self.psml_seen
        try:
            self.worker.store.upsert_list(self.fed_ids[n - 1], n, self.gen, convert_psml_packet(el, columns))
        except Exception as exc:
            self.worker.errors += 1
            self.worker.log(f"PSML conversion failed for frame {n}: {type(exc).__name__}: {exc}")

    def _on_line(self, line: str):
        try:
            n = int(line)
        except ValueError:
            return
        if 1 <= n <= len(self.fed_ids):
            self.worker.store.add_hit(filter_hash(self.expr), self.fed_ids[n - 1])

    # ---- control -----------------------------------------------------------
    def feed(self, items: list[tuple[int, dict]]) -> None:
        for pid, rec in items:
            self.fed_ids.append(pid)
            if self.kind == "main":
                self.frames[len(self.fed_ids)] = rec["data"]
        blob = b"".join(rec["hdr"] + rec["data"] for _pid, rec in items)
        for s in self.streams:
            s.feed(blob)

    @property
    def fed_count(self) -> int:
        return len(self.fed_ids)

    def pending(self) -> int:
        return self.fed_count - min(self.pdml_seen, self.psml_seen) if self.kind == "main" else 0

    @property
    def healthy(self) -> bool:
        return all(s.alive for s in self.streams)

    def error(self) -> str | None:
        for s in self.streams:
            if s.error:
                return s.error
            if s.proc.poll() not in (None, 0):
                return f"tshark exited with {s.proc.poll()}: {' '.join(s.stderr_tail[-2:])}"
        return None

    def close(self) -> None:
        for s in self.streams:
            s.close()


class DissectionWorker:
    def __init__(self, packet_dir, tshark_path: str | None = None, *, once: bool = False, parent_pid: int | None = None,
                 batch: int = 200, poll: float = 0.3, restart_after: int = 100_000, max_filters: int = 4,
                 filter_ttl: float = 300.0, drain_timeout: float = 60.0, linger: float = 0.0):
        self.dir = Path(packet_dir)
        self.tshark_path, self.once, self.parent_pid = tshark_path, once, parent_pid
        self.batch, self.poll, self.restart_after = batch, poll, restart_after
        self.max_filters, self.filter_ttl, self.drain_timeout = max_filters, filter_ttl, drain_timeout
        self.linger = linger                       # seconds to keep serving display filters after capture ends
        self._capture_over_since: float | None = None
        self.pk = PacketReader(self.dir)
        self.info: TSharkInfo | None = None
        self.store: DissectionStoreWriter | None = None
        self.stop = False
        self.errors = self.restarts = 0
        self._gen = 0
        self.main: _Feeder | None = None
        self.main_cursor = 0
        self.filter_slots: dict[str, dict] = {}
        self.session = None
        self.invocations = 0                       # TShark processes started (tests: must stay O(1), not O(packets))
        self._log_fh = None

    # ---- utilities -----------------------------------------------------------
    def next_gen(self) -> int:
        self._gen += 1
        self.invocations += 1
        return self._gen

    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        try:
            if self._log_fh is None:
                self._log_fh = open(self.dir / LOG_NAME, "a", buffering=1)
            self._log_fh.write(line + "\n")
        except OSError:
            pass

    def _capture_status(self) -> dict:
        try:
            return self.pk.status()
        except Exception:
            return {}

    # ---- feeding ------------------------------------------------------------
    def _records(self, items: list[dict]):
        """-> (ordered [(id, rec)], missing ids). Marks packets that cannot be dissected."""
        raw_ids = []
        for it in items:
            if it["has_raw"]:
                raw_ids.append(it["id"])
            else:
                self.store.mark(it["id"], "no_raw")
        recs = self.pk.read_records(raw_ids)
        ordered = []
        for pid in raw_ids:
            if pid in recs:
                ordered.append((pid, recs[pid]))
            else:
                self.store.mark(pid, "unavailable")
        return ordered

    def _feed_slot(self, kind: str, feeder: _Feeder | None, cursor: int, expr: str | None = None):
        """Feed one batch to a slot's feeder, (re)creating it if needed. -> (feeder, new_cursor, n_fed)."""
        items = self.pk.ids_after(cursor, self.batch)
        if not items:
            return feeder, cursor, 0
        ordered = self._records(items)
        new_cursor = items[-1]["id"]
        i = 0
        while i < len(ordered):
            lt = ordered[i][1]["linktype"]
            j = i
            while j < len(ordered) and ordered[j][1]["linktype"] == lt:
                j += 1
            if feeder is not None and (feeder.linktype != lt or not feeder.healthy
                                       or (kind == "main" and feeder.fed_count >= self.restart_after)):
                why = feeder.error() or ("link type change" if feeder.linktype != lt else "periodic restart")
                self.log(f"restarting {kind} TShark stream ({why}); protocol state resets")
                feeder.close()
                feeder = None
                self.restarts += 1
            if feeder is None:
                feeder = _Feeder(self, kind, lt, expr)
            try:
                feeder.feed(ordered[i:j])
            except StreamDied as exc:
                self.log(f"{kind} stream died while feeding: {exc}")
                feeder.close()
                feeder = None
                self.restarts += 1
                new_cursor = ordered[i][0] - 1          # retry this chunk with a fresh stream
                return feeder, new_cursor, i
            i = j
        return feeder, new_cursor, len(ordered)

    # ---- filters ---------------------------------------------------------------
    def _expire_filter(self, h: str, status: str = "expired") -> None:
        slot = self.filter_slots.pop(h, None)
        if slot and slot["feeder"]:
            slot["feeder"].close()
        self.store.drop_hits(h)
        self.store.set_filter(h, status=status)

    def _manage_filters(self) -> None:
        now = time.time()
        for rec in self.store.filters(("pending", "active")):
            h = rec["expr_hash"]
            if rec["status"] == "pending":
                ok, msg = validate_display_filter(self.info, rec["expr"])
                self.invocations += 1
                if not ok:
                    self.store.set_filter(h, status="invalid", message=msg)
                    continue
                if len(self.filter_slots) >= self.max_filters:
                    oldest = min(self.filter_slots, key=lambda k: self.filter_slots[k]["used"])
                    self._expire_filter(oldest)
                self.store.drop_hits(h)
                self.filter_slots[h] = {"feeder": None, "cursor": 0, "expr": rec["expr"], "used": now}
                self.store.set_filter(h, status="active", cursor=0, caught_up=0)
            elif h not in self.filter_slots:               # worker restarted: re-register
                self.filter_slots[h] = {"feeder": None, "cursor": 0, "expr": rec["expr"], "used": now}
            if now - (rec["last_used"] or now) > self.filter_ttl:
                self._expire_filter(h)
        head = self.pk.ids_after(0, 1)
        top = self.main_cursor
        for h, slot in list(self.filter_slots.items()):
            slot["used"] = now
            for _ in range(4):                              # catch up quickly on retained history
                slot["feeder"], slot["cursor"], fed = self._feed_slot("filter", slot["feeder"], slot["cursor"], slot["expr"])
                if fed == 0:
                    break
            self.store.set_filter(h, cursor=slot["cursor"], caught_up=int(bool(slot["cursor"] >= top and head)))
            if slot["feeder"] is not None and (err := slot["feeder"].error()):
                self.log(f"filter stream error for {slot['expr']!r}: {err}")
                self._expire_filter(h, "error")

    # ---- main loop -------------------------------------------------------------
    def _heartbeat(self, state: str) -> None:
        self.store.set_meta(state=state, heartbeat=time.time(), last_fed_id=self.main_cursor,
                            dissected=self.store.dissected_count(), errors=self.errors, restarts=self.restarts,
                            tshark=self.info.path, tshark_version=self.info.version, pid=os.getpid(),
                            tshark_processes_started=TSharkStream.started, mode="stream",
                            active_filters=len(self.filter_slots), session_id=self.session)

    def _drain_main(self, timeout: float) -> None:
        end = time.time() + timeout
        while self.main is not None and self.main.pending() > 0 and self.main.healthy and time.time() < end:
            time.sleep(0.05)

    def run(self) -> int:
        try:                                           # only possible in the main thread (tests run the worker in a thread)
            signal.signal(signal.SIGTERM, lambda *_: setattr(self, "stop", True))
            signal.signal(signal.SIGINT, lambda *_: setattr(self, "stop", True))
        except ValueError:
            pass
        # packet store must exist (capture started first)
        for _ in range(100):
            if self.pk.available():
                break
            time.sleep(0.2)
        else:
            print(f"packet store not found at {self.dir}", file=sys.stderr)
            return 2
        try:
            self.info = find_tshark(self.tshark_path)
        except TSharkUnavailable as exc:
            store = DissectionStoreWriter(self.dir, reset=True)
            store.set_meta(state="unavailable", message=str(exc), heartbeat=time.time())
            store.close()
            print(str(exc), file=sys.stderr)
            return 3
        self.store = DissectionStoreWriter(self.dir, reset=False)
        self.session = self._capture_status().get("session_id")
        if self.store.get_meta("session_id") == str(self.session) and self.session is not None:
            # same capture session (worker restarted): keep stored results, resume after them. TShark's protocol
            # state (TCP streams, relative sequence numbers) starts fresh from the resume point.
            self.main_cursor = self.store.resume_cursor()
            self.log(f"resuming after packet {self.main_cursor}")
        else:
            self.store.reset()
        self.store.set_meta(session_id=self.session)
        self.log(f"worker started: {self.info.path} {self.info.version}, session {self.session}")
        last_hb = last_prune = 0.0
        idle_since = None
        try:
            while not self.stop:
                cap = self._capture_status()
                if cap.get("session_id") not in (None, self.session):          # capture restarted: new session
                    self.log("capture session changed; resetting dissections")
                    if self.main:
                        self.main.close()
                    for h in list(self.filter_slots):
                        self._expire_filter(h)
                    self.main, self.main_cursor, self.session = None, 0, cap.get("session_id")
                    self.store.reset()
                self.main, self.main_cursor, fed = self._feed_slot("main", self.main, self.main_cursor)
                self._manage_filters()
                self.store.commit()
                now = time.time()
                if now - last_hb >= 1.0:
                    self._heartbeat("running" if fed else "idle")
                    self.store.commit()
                    last_hb = now
                if now - last_prune >= 10.0:
                    first = self.pk.ids_after(0, 1)
                    if first:
                        self.store.prune(first[0]["id"])
                    last_prune = now
                if fed:
                    idle_since = None
                    continue
                idle_since = idle_since or now
                capture_over = (cap.get("status") == "stopped" or (self.parent_pid and not _pid_alive(self.parent_pid))
                                or self.once)
                if capture_over:
                    self._drain_main(self.drain_timeout)
                    if self.main is None or self.main.pending() == 0 or not self.main.healthy:
                        # Capture is finished and everything is dissected. Optionally keep answering display-filter
                        # requests about the retained packets for a while (so filters work on a stopped capture).
                        self._capture_over_since = self._capture_over_since or now
                        recent = [f["last_used"] or 0 for f in self.store.filters(("pending", "active"))]
                        idle_for = now - max([self._capture_over_since, *recent])
                        if self.once or self.linger <= 0 or idle_for > self.linger:
                            break
                        self._heartbeat("lingering")
                        self.store.commit()
                time.sleep(self.poll)
        finally:
            self.log("worker stopping")
            for h in list(self.filter_slots):
                slot = self.filter_slots.pop(h)
                if slot["feeder"]:
                    slot["feeder"].close()
            if self.main:
                self._drain_main(10)
                self.main.close()
            if self.store:
                self._heartbeat("stopped")
                self.store.close()
        return 0


def spawn_dissection_worker(packet_dir, tshark_path: str | None = None, parent_pid: int | None = None):
    """Start the worker as a background process. Never raises; returns the Popen or None (with a printed reason).

    Under ``sudo`` the worker is started as the invoking user (SUDO_UID), so TShark's dissectors never run as root.
    """
    try:
        find_tshark(tshark_path)
    except TSharkUnavailable as exc:
        print(f"TShark dissection disabled: {exc}", file=sys.stderr)
        return None
    cmd = [sys.executable, str(Path(__file__).resolve()), "--packet-dir", str(packet_dir),
           "--parent-pid", str(parent_pid or os.getpid())]
    if tshark_path:
        cmd += ["--tshark-path", tshark_path]
    kwargs = {}
    env = dict(os.environ)
    try:
        if os.geteuid() == 0 and os.environ.get("SUDO_UID"):
            import pwd
            uid, gid = int(os.environ["SUDO_UID"]), int(os.environ.get("SUDO_GID", os.environ["SUDO_UID"]))
            home = pwd.getpwuid(uid).pw_dir
            env.update(HOME=home, USER=pwd.getpwuid(uid).pw_name, LOGNAME=pwd.getpwuid(uid).pw_name)
            kwargs.update(user=uid, group=gid, extra_groups=[])
        Path(packet_dir).mkdir(parents=True, exist_ok=True)
        return subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=open(Path(packet_dir) / "tshark_worker.stderr", "ab"), **kwargs)
    except Exception as exc:
        print(f"TShark dissection worker could not be started: {type(exc).__name__}: {exc}", file=sys.stderr)
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--packet-dir", default=str(Path(__file__).resolve().parent / "live_ids" / "packets"))
    ap.add_argument("--tshark-path", default=None, help="explicit tshark executable (else AI_NIDS_TSHARK, PATH, macOS locations)")
    ap.add_argument("--once", action="store_true", help="dissect what is stored, then exit")
    ap.add_argument("--parent-pid", type=int, default=None, help="exit (after draining) when this process dies")
    ap.add_argument("--linger", type=float, default=600.0,
                    help="after capture ends, keep serving display-filter requests this many idle seconds (0 = exit)")
    ap.add_argument("--batch", type=int, default=200)
    ap.add_argument("--restart-after", type=int, default=100_000,
                    help="restart the TShark stream after N packets to bound its memory (protocol state resets)")
    args = ap.parse_args(argv)
    return DissectionWorker(args.packet_dir, args.tshark_path, once=args.once, parent_pid=args.parent_pid,
                            batch=args.batch, restart_after=args.restart_after, linger=args.linger).run()


if __name__ == "__main__":
    sys.exit(main())
