"""Streamlit wrapper for the Wireshark-style three-pane view (``wireshark_view/index.html``).

The component is plain HTML/CSS/JavaScript served as a static Streamlit component (no build step). Python
supplies real data on every run: the packet-list rows, and for the selected packet the TShark protocol tree
plus the original captured bytes. Field->byte highlighting, tree expansion, pane sizes and scroll position are
handled in the browser; packet selection is sent back to Python.
"""
from __future__ import annotations

from pathlib import Path

import streamlit.components.v1 as components

_DIR = Path(__file__).resolve().parent / "wireshark_view"
_component = components.declare_component("ai_nids_wireshark_view", path=str(_DIR))

__all__ = ["wireshark_view", "build_rows", "build_detail", "verdict_label"]


def verdict_label(r: dict) -> str:
    if r.get("flow_uid") is None:
        return ""
    if r.get("flow_label"):
        p = r.get("flow_prob")
        return f"{r['flow_label']} {p:.0%}" if p is not None else r["flow_label"]
    return {"open": "unscored (open)", "unscored": "unscored", "error": "scoring error"}.get(r.get("flow_state"), "unscored")


def build_rows(rows: list[dict], t0: float) -> list[dict]:
    """Packet-list rows. TShark's own columns are used when the packet has been dissected; otherwise the
    capture-time Scapy summary is shown (flagged ``d: 0`` and rendered in italics)."""
    out = []
    for r in rows:
        done = r.get("d_proto") is not None or r.get("d_info") is not None
        out.append({
            "id": r["id"], "time": f"{r['ts'] - t0:.6f}",
            "src": (r.get("d_src") if done else None) or r.get("src_ip") or "",
            "dst": (r.get("d_dst") if done else None) or r.get("dst_ip") or "",
            "proto": (r.get("d_proto") if done else None) or r.get("app_proto") or r.get("proto") or "",
            "len": (r.get("d_len") if done else None) or r.get("wirelen") or 0,
            "info": (r.get("d_info") if done else None) if done else (r.get("scapy_info") or ""),
            "color": (r.get("d_color") or "") if done else "", "d": 1 if done else 0,
            "flow": f"F{r['flow_uid']}" if r.get("flow_uid") is not None else "", "verdict": verdict_label(r)})
    return out


_MESSAGES = {
    None: "Waiting for the TShark dissection worker to process this packet…",
    "list": "Waiting for the TShark dissection worker to process this packet…",
    "no_raw": "Raw bytes were not retained for this packet (metadata-only retention), so TShark cannot dissect it.",
    "unavailable": "This packet's raw bytes were no longer available when the worker reached it (evicted).",
    "error": "TShark output for this packet could not be converted (see tshark_worker.log).",
}


def build_detail(pk_reader, d_reader, packet_id: int) -> dict:
    """Detail payload for one packet: TShark tree + the ORIGINAL captured bytes (never TShark's copy)."""
    raw = pk_reader.get_raw(packet_id)
    d = d_reader.get_detail(packet_id) if d_reader else None
    status = d["status"] if d else None
    sources = []
    if raw:
        n, orig = len(raw["data"]), raw["origlen"]
        sources.append({"name": f"Frame ({n} bytes" + (f" of {orig}" if orig > n else "") + ")", "hex": raw["data"].hex()})
    nodes, message, title = None, None, ""
    if d and status == "ok" and d.get("nodes"):
        nodes = d["nodes"]
        sources += d.get("extra_sources") or []
        if d.get("frame_no") not in (None, packet_id):
            title = f"Capture packet #{packet_id} = TShark frame {d['frame_no']}"
    else:
        message = _MESSAGES.get(status, _MESSAGES["error"])
    return {"id": packet_id, "rev": f"{status}:{len(sources)}", "nodes": nodes, "sources": sources,
            "message": message, "title": title}


def wireshark_view(rows, detail, selected, follow, status, *, height: int = 760, show_hidden: bool = False, key: str = "ws"):
    """Render the component; returns ``{'selected': id, 'nonce': n}`` after a user click, else None."""
    return _component(rows=rows, detail=detail, selected=selected, follow=follow, status=status, height=height,
                      showHidden=show_hidden, key=key, default=None)
