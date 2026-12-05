"""Packet Inspection Engine (Component A).

* Decodes individual packets with Scapy: metadata for the packet list, layer-by-layer
  field dumps and hex/ASCII views for the inspector.
* Persists bounded packet metadata (+ optional raw frames) through ``packet_store``.
* Receives flow *associations* (flow-instance ID, direction, verdict) as plain dicts from
  the flow IDS; it never imports the 48-feature schema, the flow feature extractor or any
  ML model, and works when the Random Forest cannot be loaded.

Decoding helpers (``parse_frame``, ``layers_tree``, ``hexdump_rows`` ...) are used both by the
capture process and by the Streamlit dashboard (which decodes stored raw bytes on demand).
TLS application data is never decrypted; only record/handshake metadata is shown.
"""
from __future__ import annotations

import ipaddress
import logging
import queue
import threading
import time

from scapy.layers.dns import DNS
from scapy.layers.inet import ICMP, IP, TCP, UDP
from scapy.layers.inet6 import IPv6
from scapy.layers.l2 import ARP, Ether, Loopback
from scapy.packet import NoPayload, Packet, Padding, Raw

from packet_store import PacketStoreWriter, RetentionConfig, StoreLockedError  # noqa: F401  (re-exported)

log = logging.getLogger("ai_nids.packets")

__all__ = ["PacketInspector", "RetentionConfig", "StoreLockedError", "extract_metadata", "parse_frame",
           "layers_tree", "hexdump_rows", "format_hexdump", "transport_payload", "flags_pretty",
           "tls_summary", "LINKTYPE_NAMES"]

LINKTYPE_NAMES = {0: "NULL/Loopback (BSD)", 1: "Ethernet", 101: "Raw IP"}
FLAG_ORDER = "FSRPAUEC"
FLAG_NAMES = {"F": "FIN", "S": "SYN", "R": "RST", "P": "PSH", "A": "ACK", "U": "URG", "E": "ECE", "C": "CWR"}
ICMP_NAMES = {0: "Echo reply", 3: "Destination unreachable", 5: "Redirect", 8: "Echo request",
              11: "Time exceeded", 13: "Timestamp request", 14: "Timestamp reply"}
HTTP_STARTS = (b"GET ", b"POST ", b"PUT ", b"HEAD ", b"DELETE ", b"OPTIONS ", b"PATCH ", b"CONNECT ", b"HTTP/1.")
TLS_RECORDS = {20: "ChangeCipherSpec", 21: "Alert", 22: "Handshake", 23: "Application Data"}
TLS_VERSIONS = {(3, 0): "SSL 3.0", (3, 1): "TLS 1.0", (3, 2): "TLS 1.1", (3, 3): "TLS 1.2", (3, 4): "TLS 1.3"}
TLS_HANDSHAKES = {1: "ClientHello", 2: "ServerHello", 4: "NewSessionTicket", 11: "Certificate",
                  12: "ServerKeyExchange", 13: "CertificateRequest", 14: "ServerHelloDone",
                  15: "CertificateVerify", 16: "ClientKeyExchange", 20: "Finished"}


def flags_pretty(letters) -> str:
    if not isinstance(letters, str) or not letters:   # None / NaN (pandas) / empty
        return ""
    return ",".join(FLAG_NAMES[c] for c in FLAG_ORDER if c in letters)


def _norm_ip(value) -> str | None:
    if value is None:
        return None
    try:
        return str(ipaddress.ip_address(str(value)))
    except ValueError:
        return str(value)


# =============================================================================
# Decoding
# =============================================================================
def linktype_of(pkt) -> int | None:
    if isinstance(pkt, Ether):
        return 1
    if isinstance(pkt, Loopback):
        return 0
    if isinstance(pkt, (IP, IPv6)):
        return 101
    return None


def parse_frame(raw: bytes, linktype: int | None):
    """Decode stored raw bytes back into a Scapy packet (used by the dashboard)."""
    if linktype == 1:
        return Ether(raw)
    if linktype == 0:
        return Loopback(raw)
    if linktype in (101, 12, 228, 229) and raw:
        version = raw[0] >> 4
        return IP(raw) if version == 4 else IPv6(raw) if version == 6 else Raw(raw)
    return Raw(raw)


def transport_payload(pkt) -> bytes:
    """Bytes carried above the TCP/UDP/ICMP header (Ethernet padding removed)."""
    for layer in (TCP, UDP, ICMP):
        if layer in pkt:
            data = bytes(pkt[layer].payload)
            if Padding in pkt:
                pad = len(bytes(pkt[Padding]))
                if 0 < pad <= len(data):
                    data = data[:-pad]
            return data
    return b""


def tls_summary(p: bytes) -> str | None:
    """Metadata from a TLS record header / handshake. Never decrypts anything."""
    if len(p) < 5 or p[0] not in TLS_RECORDS or p[1] != 3 or p[2] > 4:
        return None
    rec_len = int.from_bytes(p[3:5], "big")
    if rec_len == 0 or rec_len > 16384 + 2048:
        return None
    ver = TLS_VERSIONS.get((p[1], p[2]), "TLS")
    if p[0] == 23:
        return f"Application Data ({ver} record, {rec_len} bytes, encrypted)"
    if p[0] == 22 and len(p) >= 6:
        name = TLS_HANDSHAKES.get(p[5], f"type {p[5]}")
        sni = _client_hello_sni(p) if p[5] == 1 else None
        return f"Handshake: {name}" + (f" (SNI {sni})" if sni else "") + f" [{ver} record]"
    return f"{TLS_RECORDS[p[0]]} [{ver} record]"


def _client_hello_sni(p: bytes) -> str | None:
    try:
        i = 5 + 4 + 2 + 32                    # record hdr, handshake hdr, version, random
        i += 1 + p[i]                         # session id
        i += 2 + int.from_bytes(p[i:i + 2], "big")   # cipher suites
        i += 1 + p[i]                         # compression methods
        end = i + 2 + int.from_bytes(p[i:i + 2], "big")
        i += 2
        while i + 4 <= min(end, len(p)):
            etype, elen = int.from_bytes(p[i:i + 2], "big"), int.from_bytes(p[i + 2:i + 4], "big")
            if etype == 0 and i + 9 <= len(p):
                nlen = int.from_bytes(p[i + 7:i + 9], "big")
                name = p[i + 9:i + 9 + nlen]
                return name.decode("ascii", "replace") if len(name) == nlen and nlen else None
            i += 4 + elen
    except IndexError:
        return None
    return None


def _dns_info(pkt) -> str:
    try:
        d = pkt[DNS]
        qd = d.qd[0] if isinstance(d.qd, list) else d.qd
        name = qd.qname.decode("ascii", "replace").rstrip(".") if qd is not None else ""
        qtype = qd.get_field("qtype").i2repr(qd, qd.qtype) if qd is not None else ""
        return f"{'Response' if d.qr else 'Query'} 0x{d.id:04x} {qtype} {name}".strip()
    except Exception:
        return "DNS message"


def _detect_app(pkt, payload: bytes):
    if DNS in pkt:
        return "DNS", _dns_info(pkt)
    if TCP in pkt and payload:
        if payload.startswith(HTTP_STARTS):
            return "HTTP", payload.split(b"\r\n", 1)[0][:120].decode("latin-1", "replace")
        tls = tls_summary(payload)
        if tls:
            return "TLS", tls
    return None, None


def extract_metadata(pkt):
    """Return ``(meta, raw_frame_bytes, hdr_end)`` for one Scapy packet.

    ``hdr_end`` is the offset where transport payload starts (None for packets without a
    TCP/UDP/ICMP payload notion); it is used by payload-retention modes.
    """
    raw = bytes(getattr(pkt, "original", b"") or bytes(pkt))
    m = {"ts": float(pkt.time), "caplen": len(raw), "wirelen": int(getattr(pkt, "wirelen", None) or len(raw)),
         "linktype": linktype_of(pkt), "eth_src": None, "eth_dst": None, "ethertype": None, "ip_ver": None,
         "src_ip": None, "dst_ip": None, "ttl": None, "src_port": None, "dst_port": None, "proto": None,
         "app_proto": None, "tcp_flags": None, "info": ""}
    if Ether in pkt:
        eth = pkt[Ether]
        m.update(eth_src=eth.src, eth_dst=eth.dst, ethertype=int(eth.type))
    if IP in pkt:
        ip = pkt[IP]
        m.update(ip_ver=4, src_ip=_norm_ip(ip.src), dst_ip=_norm_ip(ip.dst), ttl=int(ip.ttl), proto=f"IP/{int(ip.proto)}")
    elif IPv6 in pkt:
        ip6 = pkt[IPv6]
        m.update(ip_ver=6, src_ip=_norm_ip(ip6.src), dst_ip=_norm_ip(ip6.dst), ttl=int(ip6.hlim), proto=f"IPv6/{int(ip6.nh)}")
    elif ARP in pkt:
        arp = pkt[ARP]
        m.update(proto="ARP", src_ip=_norm_ip(arp.psrc), dst_ip=_norm_ip(arp.pdst))
        m["info"] = (f"Who has {arp.pdst}? Tell {arp.psrc}" if arp.op == 1
                     else f"{arp.psrc} is at {arp.hwsrc}" if arp.op == 2 else f"ARP op {arp.op}")
    elif m["ethertype"] is not None:
        m["proto"] = f"ETH/0x{m['ethertype']:04x}"
    else:
        m["proto"] = "OTHER"

    payload, hdr_end = b"", None
    pad = len(bytes(pkt[Padding])) if Padding in pkt else 0
    if TCP in pkt:
        t = pkt[TCP]
        flags = str(t.flags)
        payload = transport_payload(pkt)
        m.update(proto="TCP", src_port=int(t.sport), dst_port=int(t.dport), tcp_flags=flags)
        m["info"] = (f"{t.sport} → {t.dport} [{flags_pretty(flags)}] Seq={t.seq} Ack={t.ack} "
                     f"Win={t.window} Len={len(payload)}")
    elif UDP in pkt:
        u = pkt[UDP]
        payload = transport_payload(pkt)
        m.update(proto="UDP", src_port=int(u.sport), dst_port=int(u.dport))
        m["info"] = f"{u.sport} → {u.dport} Len={len(payload)}"
    elif ICMP in pkt:
        ic = pkt[ICMP]
        payload = transport_payload(pkt)
        m["proto"] = "ICMP"
        m["info"] = f"{ICMP_NAMES.get(int(ic.type), f'type {int(ic.type)}')} (code {int(ic.code)})"
    elif m["ip_ver"] == 6 and any(layer.__name__.startswith("ICMPv6") for layer in pkt.layers()):
        m["proto"] = "ICMPv6"
        m["info"] = next(layer.__name__ for layer in pkt.layers() if layer.__name__.startswith("ICMPv6"))
    if m["proto"] in ("TCP", "UDP", "ICMP"):
        hdr_end = max(0, len(raw) - pad - len(payload))
    app, summary = _detect_app(pkt, payload)
    if app:
        m["app_proto"] = app
        m["info"] = summary if app != "DNS" else f"{m['info']} | {summary}"
        if app in ("HTTP", "TLS"):
            m["info"] = f"{summary}  ({m['src_port']} → {m['dst_port']})"
    return m, raw, hdr_end


# =============================================================================
# Dissection for the inspector panel
# =============================================================================
def _clip(text: str, limit: int = 240) -> str:
    return text if len(text) <= limit else text[:limit] + f"… (+{len(text) - limit} chars)"


def layers_tree(pkt) -> list[dict]:
    """Layer-by-layer field list. Missing layers simply do not appear."""
    out, layer = [], pkt
    while isinstance(layer, Packet) and not isinstance(layer, NoPayload):
        fields = []
        for f in layer.fields_desc:
            try:
                value = layer.getfieldval(f.name)
                shown = f.i2repr(layer, value)
            except Exception:
                shown = "<unreadable>"
            if isinstance(layer, (Raw, Padding)) and f.name == "load":
                shown = f"{len(bytes(layer))} bytes"
            fields.append((f.name, _clip(str(shown))))
        try:
            summary = _clip(layer.summary(), 160)
        except Exception:
            summary = ""
        out.append({"name": layer.name, "class": type(layer).__name__, "summary": summary, "fields": fields})
        layer = layer.payload
    return out


def hexdump_rows(data: bytes, limit: int = 512, width: int = 16):
    """Return ``(rows, truncated, total)``; rows are ``(offset, hex, ascii)``."""
    view = data[:limit]
    rows = []
    for off in range(0, len(view), width):
        chunk = view[off:off + width]
        hx = " ".join(f"{b:02x}" for b in chunk[:8])
        if len(chunk) > 8:
            hx += "  " + " ".join(f"{b:02x}" for b in chunk[8:])
        asc = "".join(chr(b) if 32 <= b < 127 else "." for b in chunk)
        rows.append((off, hx, asc))
    return rows, len(data) > limit, len(data)


def format_hexdump(data: bytes, limit: int = 512, width: int = 16) -> str:
    rows, truncated, total = hexdump_rows(data, limit, width)
    lines = [f"{off:08x}  {hx:<{width * 3 + 1}} |{asc}|" for off, hx, asc in rows]
    if truncated:
        lines.append(f"... truncated: showing {min(limit, total)} of {total} bytes")
    return "\n".join(lines) if lines else "(no bytes)"


# =============================================================================
# Capture-side facade
# =============================================================================
class PacketInspector:
    """Fan-out target for the single Scapy capture callback.

    ``ingest`` is cheap and non-blocking (decode + bounded queue put); a daemon writer
    thread persists batches. If the queue is full the packet is *dropped and counted*
    rather than stalling flow processing.
    """

    BATCH = 500

    def __init__(self, directory, retention: RetentionConfig | None = None, iface=None, bpf_filter=None, **meta):
        self.ret = (retention or RetentionConfig()).validate()
        self.writer = PacketStoreWriter(directory, self.ret)   # raises StoreLockedError on duplicate sessions
        self.queue: "queue.Queue[dict]" = queue.Queue(maxsize=self.ret.queue_size)
        self.seen = self.dropped = self.decode_errors = self.writer_errors = self.lost_events = 0
        self._stop = threading.Event()
        self._closed = False
        self.writer.set_meta(iface=iface or "default", bpf_filter=bpf_filter or "", **meta)
        self._thread = threading.Thread(target=self._run, name="packet-writer", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------ capture-thread API
    def set_capture_info(self, **kv) -> None:
        self._put_control({"t": "meta", "kv": kv})

    def ingest(self, pkt, assignment: dict | None = None) -> int:
        """Record one packet. ``assignment`` is the flow association dict (or None)."""
        self.seen += 1
        pid = self.seen
        raw_keep = None
        try:
            meta, raw, hdr_end = extract_metadata(pkt)
            raw_keep = self._retained(raw, meta, hdr_end)
        except Exception as exc:           # never let one bad packet disturb capture
            self.decode_errors += 1
            meta = {"ts": time.time(), "proto": "ERROR", "info": f"decode error: {type(exc).__name__}"}
        meta["id"] = pid
        try:
            self.queue.put_nowait({"t": "pkt", "meta": meta, "raw": raw_keep, "flow": assignment})
        except queue.Full:
            self.dropped += 1
        return pid

    def flow_closed(self, flow_info: dict, state: str, prob=None, pred=None, label=None, threshold=None, note=None):
        self._put_control({"t": "flow", "flow": flow_info,
                           "verdict": {"state": state, "prob": prob, "pred": pred, "label": label,
                                       "threshold": threshold, "note": note, "scored_ts": time.time()}})

    def _put_control(self, ev: dict) -> None:
        try:
            self.queue.put(ev, timeout=2.0)
        except queue.Full:
            self.lost_events += 1

    def _retained(self, raw: bytes, meta: dict, hdr_end):
        mode = self.ret.payload_mode
        if mode == "metadata" or meta.get("linktype") is None:
            return None
        if hdr_end is None:
            return raw if mode == "full" else raw[:128]
        payload_len = len(raw) - hdr_end
        if mode == "headers":
            return raw[:hdr_end]
        return raw[:hdr_end + self.ret.payload_bytes] if payload_len > self.ret.payload_bytes else raw

    # ------------------------------------------------------------------ writer thread
    def _run(self) -> None:
        last_hb = 0.0
        while True:
            batch = []
            try:
                batch.append(self.queue.get(timeout=0.25))
            except queue.Empty:
                pass
            while len(batch) < self.BATCH:
                try:
                    batch.append(self.queue.get_nowait())
                except queue.Empty:
                    break
            if batch:
                self._flush(batch)
            now = time.time()
            if now - last_hb >= 1.0:
                self._heartbeat(); last_hb = now
            if self._stop.is_set() and self.queue.empty():
                break

    def _flush(self, batch: list) -> None:
        for ev in batch:
            if ev["t"] == "meta":
                try:
                    self.writer.set_meta(**ev["kv"])
                except Exception:
                    log.exception("meta update failed")
        data = [ev for ev in batch if ev["t"] != "meta"]
        if not data:
            return
        try:
            self.writer.write_batch(data)
        except Exception:
            log.exception("batch write failed; retrying events one by one")
            for ev in data:
                try:
                    self.writer.write_batch([ev])
                except Exception:
                    self.writer_errors += 1

    def _heartbeat(self) -> None:
        try:
            self.writer.set_meta(heartbeat=time.time(), packets_seen=self.seen, packets_dropped=self.dropped,
                                 decode_errors=self.decode_errors, writer_errors=self.writer_errors,
                                 lost_events=self.lost_events, queue_depth=self.queue.qsize(),
                                 packets_stored_total=self.writer.stored_total)
        except Exception:
            log.exception("heartbeat failed")

    # ------------------------------------------------------------------ lifecycle
    def close(self) -> None:
        """Flush the queue, stop the writer, mark the session stopped, release the lock."""
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        self._thread.join(timeout=20)
        self._heartbeat()
        self.writer.close("stopped")

    def flush(self, timeout: float = 5.0) -> None:
        """Block until queued events are written (used by tests and replay)."""
        end = time.time() + timeout
        while time.time() < end and not self.queue.empty():
            time.sleep(0.02)
        time.sleep(0.3)
