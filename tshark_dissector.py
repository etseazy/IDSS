"""TShark dissection service (Wireshark's engine; no protocol decoding is reimplemented here).

* ``find_tshark``           locate + verify an executable (explicit path, env var, PATH, macOS locations).
* ``convert_pdml_packet``   PDML ``<packet>`` -> compact JSON-able protocol tree, with *verified* byte ranges.
* ``convert_psml_packet``   PSML ``<packet>`` -> packet-list columns exactly as Wireshark computes them.
* ``TSharkStream``          ONE long-lived TShark subprocess fed a PCAP stream on stdin (never one process per
                            packet), parsed incrementally with a real XML pull parser.
* ``validate_display_filter`` ask TShark itself whether a display filter is valid.

Everything is invoked with argument lists (no shell). TShark's output is parsed with an XML parser; no
regular expressions or string splitting are used on PDML/PSML.

Byte offsets. PDML gives ``pos``/``size`` but *not* which data source they refer to: for reassembled data
(e.g. an HTTP response split over TCP segments) the offsets point into the reassembled buffer, not into the
captured frame. We therefore never trust an offset blindly: each field's raw ``value``/``unmaskedvalue`` is
compared with the bytes at that offset in the captured frame (and in any reassembled buffer TShark exposes);
a node only gets a highlightable byte range when the bytes really match (``s`` = source index, ``vf`` = 1) or
when it inherits the verified source of its protocol (``vf`` = 0). Otherwise there is no highlight.
"""
from __future__ import annotations

import os
import shutil
import struct
import subprocess
import threading
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Callable

__all__ = ["TSharkUnavailable", "TSharkInfo", "find_tshark", "INSTALL_HELP", "convert_pdml_packet",
           "convert_psml_packet", "TSharkStream", "validate_display_filter", "check_filter_text",
           "dissect_pcap_bytes", "parse_pcap_frames", "color_class", "StreamDied", "MAX_NODES"]

INSTALL_HELP = """TShark (part of Wireshark) was not found.
  macOS (Homebrew):   brew install wireshark          # installs the tshark command-line tool
  macOS (installer):  https://www.wireshark.org/download.html  (tshark is inside /Applications/Wireshark.app/Contents/MacOS/)
  Debian/Ubuntu:      sudo apt install tshark
Then either put tshark on PATH, set AI_NIDS_TSHARK=/full/path/to/tshark, or pass --tshark-path."""

MAC_PATHS = ("/Applications/Wireshark.app/Contents/MacOS/tshark", "/opt/homebrew/bin/tshark",
             "/usr/local/bin/tshark", "/usr/bin/tshark")
WIN_PATHS = (r"C:\Program Files\Wireshark\tshark.exe", r"C:\Program Files (x86)\Wireshark\tshark.exe")
MAX_NODES = 6000            # per packet; a pathological tree is truncated (visibly), never unbounded
MAX_FILTER_LEN = 1000
REASSEMBLED_SUFFIX = ".reassembled.data"


class TSharkUnavailable(RuntimeError):
    """TShark is missing or not executable."""


class StreamDied(RuntimeError):
    """The TShark subprocess exited or its pipe broke."""


@dataclass(frozen=True)
class TSharkInfo:
    path: str
    version: str
    version_tuple: tuple


def _candidates(explicit: str | None):
    if explicit:
        yield explicit
    env = os.environ.get("AI_NIDS_TSHARK")
    if env:
        yield env
    found = shutil.which("tshark")
    if found:
        yield found
    yield from MAC_PATHS
    yield from WIN_PATHS


def find_tshark(explicit: str | None = None) -> TSharkInfo:
    """Return a verified TShark, or raise ``TSharkUnavailable`` with install help.

    The executable is actually run (``tshark -v``); merely existing on disk is not enough.
    """
    tried = []
    seen = set()
    for cand in _candidates(explicit):
        if cand in seen:
            continue
        seen.add(cand)
        if not (os.path.isfile(cand) and os.access(cand, os.X_OK)):
            tried.append(f"{cand} (not found)")
            continue
        try:
            out = subprocess.run([cand, "-v"], capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.SubprocessError) as exc:
            tried.append(f"{cand} ({type(exc).__name__})")
            continue
        first = (out.stdout or out.stderr).splitlines()[0] if (out.stdout or out.stderr) else ""
        tokens = first.split()
        if out.returncode != 0 or not tokens or tokens[0] != "TShark":
            tried.append(f"{cand} (not TShark: {first[:40]!r})")
            continue
        version = tokens[2].rstrip(".") if len(tokens) > 2 else "unknown"
        parts = []
        for piece in version.split("."):
            try:
                parts.append(int(piece))
            except ValueError:
                break
        return TSharkInfo(os.path.abspath(cand), version, tuple(parts))
    raise TSharkUnavailable(INSTALL_HELP + "\nTried: " + "; ".join(tried or ["nothing on PATH"]))


# =============================================================================
# PDML -> tree
# =============================================================================
def _int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _hex_bytes(value):
    if value is None:
        return None
    try:
        return bytes.fromhex(value)
    except ValueError:
        return None


class _Budget:
    def __init__(self, limit: int):
        self.left = limit


def _convert(elem, budget: _Budget, sources: list, names: dict):
    """One PDML ``proto``/``field`` element -> node dict (children recursed; ``_r`` = raw bytes for verification)."""
    budget.left -= 1
    name = elem.get("name", "")
    show = elem.get("show")
    label = elem.get("showname") or show or name
    node = {"k": "p" if elem.tag == "proto" else "f", "n": name, "l": label,
            "p": _int(elem.get("pos")), "z": _int(elem.get("size")), "c": []}
    if show is not None and show not in label:
        node["v"] = show
    if elem.get("hide") == "yes":
        node["h"] = 1
    if elem.get("unmaskedvalue") is not None:
        node["bf"] = 1                                   # bit-field: the label already shows the TShark bit pattern
    raw = _hex_bytes(elem.get("unmaskedvalue") if elem.get("unmaskedvalue") is not None else elem.get("value"))
    node["_r"] = raw
    if name in ("tcp.flags.reset", "tcp.flags.syn", "tcp.flags.fin", "tcp.analysis.flags",
                "tcp.analysis.window_update", "frame.number", "frame.len", "frame.protocols", "frame.time_epoch",
                "frame.cap_len", "_ws.malformed"):
        names.setdefault(name, show)
    if name.endswith(REASSEMBLED_SUFFIX) and raw:
        sources.append({"name": f"Reassembled {name.split('.')[0].upper()} ({len(raw)} bytes)", "bytes": raw})
    for child in elem:
        if child.tag not in ("field", "proto"):
            continue
        if budget.left <= 0:
            node["c"].append({"k": "f", "n": "", "l": "[... tree truncated: too many fields ...]", "p": None, "z": None, "c": []})
            break
        node["c"].append(_convert(child, budget, sources, names))
    return node


def _ok_sets(node, srcs):
    """Pass 1: for each node, the set of source indexes whose bytes equal the node's raw value (None = unverifiable)."""
    raw, p, z = node.get("_r"), node.get("p"), node.get("z")
    ok = None
    if raw is not None and p is not None and z and len(raw) == z:
        ok = {i for i, b in enumerate(srcs) if p + z <= len(b) and b[p:p + z] == raw}
    node["_ok"] = ok
    for child in node["c"]:
        _ok_sets(child, srcs)


def _leaf_sets(node):
    out = [node["_ok"]] if node["_ok"] is not None else []
    for child in node["c"]:
        out += _leaf_sets(child)
    return out


def _vote(sets, n):
    votes = [sum(1 for s in sets if i in s) for i in range(n)]
    best = max(votes) if votes else 0
    return votes.index(best) if best > 0 else None


def _assign(node, srcs, parent_src):
    """Pass 2: pick the data source for each node. ``parent_src`` -1 = parent is known NOT to map to any source."""
    p, z, own = node.get("p"), node.get("z"), node["_ok"]
    sets = _leaf_sets(node)
    chosen, verified, failed = None, 0, False
    if own is not None:                                   # has its own raw value: verify directly
        if parent_src is not None and parent_src in own:
            chosen, verified = parent_src, 1
        elif own:
            chosen, verified = min(own), 1
        else:
            failed = True
    elif sets:                                            # verifiable only through descendants (e.g. a protocol)
        chosen = _vote(sets, len(srcs))
        verified, failed = (1, False) if chosen is not None else (0, True)
    elif parent_src not in (None, -1):                    # nothing to verify: same data source as parent, unverified
        chosen = parent_src
    inherited = chosen
    if chosen is not None and (z in (None, 0) or p is None or p + z > len(srcs[chosen])):
        chosen = None                                     # zero-length / out-of-range: no byte range to highlight
    if chosen is not None:
        node["s"], node["vf"] = chosen, verified
    child_src = -1 if failed else (inherited if inherited is not None else parent_src)
    for child in node["c"]:
        _assign(child, srcs, child_src)
    node.pop("_ok", None)
    node.pop("_r", None)


def color_class(protocols: str, names: dict) -> str:
    """Wireshark-inspired subset of the default colouring rules, derived only from TShark's own output."""
    chain = (protocols or "").split(":")
    if "tcp.analysis.flags" in names and "tcp.analysis.window_update" not in names:
        return "badtcp"
    if "arp" in chain:
        return "arp"
    if "icmp" in chain or "icmpv6" in chain:
        return "icmp"
    if names.get("tcp.flags.reset") == "True":
        return "rst"
    if "http" in chain or "http2" in chain:
        return "http"
    if names.get("tcp.flags.syn") == "True" or names.get("tcp.flags.fin") == "True":
        return "synfin"
    if "tcp" in chain:
        return "tcp"
    if "udp" in chain:
        return "udp"
    return ""


def convert_pdml_packet(pkt, frame: bytes | None) -> dict:
    """PDML ``<packet>`` element -> ``{'frame_no','protocols','nodes','sources','color','meta'}``.

    ``frame`` are the original captured bytes (source 0) used to *verify* offsets; if None, no highlight data
    is produced. ``sources`` lists additional TShark data sources (reassembled buffers) as hex.
    """
    budget, extra, names = _Budget(MAX_NODES), [], {}
    nodes = []
    for proto in pkt:
        if proto.tag != "proto":
            continue
        pname = proto.get("name", "")
        if pname == "geninfo":
            continue                                        # not shown by Wireshark's detail pane
        if pname == "fake-field-wrapper":                   # Wireshark shows these items at top level
            for child in proto:
                if child.tag in ("field", "proto"):
                    nodes.append(_convert(child, budget, extra, names))
            continue
        nodes.append(_convert(proto, budget, extra, names))
    srcs = [frame or b""] + [e["bytes"] for e in extra]
    if frame:
        for node in nodes:
            _ok_sets(node, srcs)
            _assign(node, srcs, 0 if node["k"] == "p" else None)
    else:
        def strip(n):
            n.pop("_r", None)
            for c in n["c"]:
                strip(c)
        for node in nodes:
            strip(node)
    protocols = names.get("frame.protocols") or ""
    return {"frame_no": _int(names.get("frame.number")), "protocols": protocols, "nodes": nodes,
            "sources": [{"name": e["name"], "hex": e["bytes"].hex()} for e in extra],
            "color": color_class(protocols, names),
            "meta": {"len": _int(names.get("frame.len")), "epoch": names.get("frame.time_epoch"),
                     "malformed": "_ws.malformed" in names}}


def convert_psml_packet(pkt, columns: list[str]) -> dict:
    """PSML ``<packet>`` -> packet-list columns (No., Time, Source, Destination, Protocol, Length, Info)."""
    cells = [(s.text or "").strip() for s in pkt.findall("section")]
    row = {columns[i].lower() if i < len(columns) else f"col{i}": cells[i] for i in range(len(cells))}
    return {"no": _int(row.get("no.")), "time": row.get("time", ""), "source": row.get("source", ""),
            "destination": row.get("destination", ""), "protocol": row.get("protocol", ""),
            "length": _int(row.get("length")), "info": row.get("info", "")}


# =============================================================================
# Long-lived subprocess
# =============================================================================
class TSharkStream:
    """One TShark process reading a PCAP *stream* on stdin and writing XML/text on stdout.

    ``kind``: 'pdml' | 'psml' (XML, elements delivered via ``on_element``) or 'lines' (text lines via ``on_line``,
    used with ``-Y`` display filters). Packets are fed with ``feed`` (global header first, then records); TShark
    emits output as it reads (``-l``), so results arrive while the stream stays open and the dissection state
    (TCP streams, reassembly, relative sequence numbers) continues across packets exactly as in a live capture.
    """

    started = 0                                   # class-wide number of TShark processes started

    def __init__(self, info: TSharkInfo, kind: str, *, on_element: Callable | None = None,
                 on_line: Callable[[str], None] | None = None, display_filter: str | None = None,
                 name: str = "tshark"):
        self.info, self.kind, self.name = info, kind, name
        self.on_element, self.on_line = on_element, on_line
        self.error: str | None = None
        self.stderr_tail: list[str] = []
        self.packets_fed = 0
        TSharkStream.started += 1                 # process counter (tests assert this stays O(1), not O(packets))
        args = ["-r", "-", "-l", "-n"]
        if kind == "lines":
            args += ["-T", "fields", "-e", "frame.number"]
        else:
            args += ["-T", kind]
        if display_filter:
            args += ["-Y", display_filter]
        self.proc = subprocess.Popen([info.path, *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, bufsize=0)
        self._wlock = threading.Lock()
        self._threads = [threading.Thread(target=self._read_out, name=f"{name}-out", daemon=True),
                         threading.Thread(target=self._read_err, name=f"{name}-err", daemon=True)]
        for t in self._threads:
            t.start()

    @property
    def alive(self) -> bool:
        return self.proc.poll() is None and self.error is None

    def feed(self, data: bytes) -> None:
        with self._wlock:
            try:
                self.proc.stdin.write(data)
                self.proc.stdin.flush()
            except (BrokenPipeError, OSError, ValueError) as exc:
                raise StreamDied(f"{self.name}: {type(exc).__name__}") from exc

    def _read_out(self) -> None:
        fd = self.proc.stdout.fileno()
        try:
            if self.kind == "lines":
                buf = b""
                while True:
                    chunk = os.read(fd, 65536)
                    if not chunk:
                        break
                    buf += chunk
                    *lines, buf = buf.split(b"\n")
                    for line in lines:
                        if self.on_line:
                            self.on_line(line.decode("utf-8", "replace").strip())
                return
            parser = ET.XMLPullParser(events=("start", "end"))
            root, columns = None, []
            while True:
                chunk = os.read(fd, 65536)
                if not chunk:
                    break
                parser.feed(chunk)
                for event, el in parser.read_events():
                    if event == "start":
                        if root is None:
                            root = el
                    elif el.tag == "structure":
                        columns = [(s.text or "").strip() for s in el.findall("section")]
                        if self.on_element:
                            self.on_element(el, columns)
                    elif el.tag == "packet":
                        try:
                            if self.on_element:
                                self.on_element(el, columns)
                        finally:
                            el.clear()
                            if root is not None:
                                root.clear()
        except ET.ParseError as exc:
            self.error = f"XML parse error: {exc}"
        except Exception as exc:                              # callback failure must not hang the pipe
            self.error = f"{type(exc).__name__}: {exc}"

    def _read_err(self) -> None:
        for raw in iter(self.proc.stderr.readline, b""):
            self.stderr_tail = (self.stderr_tail + [raw.decode("utf-8", "replace").rstrip()])[-20:]

    def close(self, timeout: float = 20.0) -> None:
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=5)
        for t in self._threads:
            t.join(timeout=5)


# =============================================================================
# One-shot helpers
# =============================================================================
def check_filter_text(expr: str) -> str:
    """Validate shape only (length, control characters). Syntax is checked by TShark itself."""
    expr = (expr or "").strip()
    if not expr:
        raise ValueError("empty display filter")
    if len(expr) > MAX_FILTER_LEN:
        raise ValueError(f"display filter longer than {MAX_FILTER_LEN} characters")
    if any(ord(c) < 32 and c != "\t" for c in expr):
        raise ValueError("display filter contains control characters")
    return expr


EMPTY_PCAP = struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 262144, 1)


def validate_display_filter(info: TSharkInfo, expr: str) -> tuple[bool, str]:
    """Ask TShark whether ``expr`` is a valid display filter. Returns (ok, message)."""
    try:
        expr = check_filter_text(expr)
    except ValueError as exc:
        return False, str(exc)
    try:
        out = subprocess.run([info.path, "-r", "-", "-n", "-Y", expr], input=EMPTY_PCAP, capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"could not run tshark: {type(exc).__name__}"
    if out.returncode == 0:
        return True, ""
    lines = [ln for ln in out.stderr.decode("utf-8", "replace").splitlines() if ln.strip() and "dangerous" not in ln]
    return False, " ".join(lines)[:300] or "invalid display filter"


def parse_pcap_frames(pcap: bytes) -> list[bytes]:
    """Frames of a classic libpcap file (used to verify offsets in the one-shot helper)."""
    magic = pcap[:4]
    endian = "<" if magic in (b"\xd4\xc3\xb2\xa1", b"\x4d\x3c\xb2\xa1") else ">"
    pos, frames = 24, []
    while pos + 16 <= len(pcap):
        _s, _u, caplen, _o = struct.unpack(endian + "IIII", pcap[pos:pos + 16])
        frames.append(pcap[pos + 16:pos + 16 + caplen])
        pos += 16 + caplen
    return frames


def dissect_pcap_bytes(info: TSharkInfo, pcap: bytes, timeout: float = 300) -> list[dict]:
    """Dissect a whole classic PCAP with ONE tshark invocation (tests, tools). Returns converted packets in order."""
    frames = parse_pcap_frames(pcap)
    out = subprocess.run([info.path, "-r", "-", "-n", "-T", "pdml"], input=pcap, capture_output=True, timeout=timeout)
    if out.returncode != 0 and not out.stdout:
        raise RuntimeError(out.stderr.decode("utf-8", "replace")[:300])
    root = ET.fromstring(out.stdout)
    return [convert_pdml_packet(p, frames[i] if i < len(frames) else None) for i, p in enumerate(root.findall("packet"))]
