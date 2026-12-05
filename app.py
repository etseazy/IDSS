"""AI-NIDS | Network Intrusion Detection dashboard (read-only SOC-style console).

Pages: Live Monitor and Demo Analytics (flow predictions from the CSV written by
``live_ids.py``), plus Packet Inspector and Flow Investigation (individual packets and
their flows, read from the packet store written by the same capture process).

Each CSV row is one *scored flow* (a completed or expired bidirectional flow), never an
individual packet. The dashboard never starts or stops capture, never opens a sniffer, and
has no ground-truth labels for live traffic.
"""
from __future__ import annotations

import inspect
import json
import os
import time
from datetime import datetime
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:  # existing project dependency
    from streamlit_autorefresh import st_autorefresh
except ImportError:  # dashboard still works, only without auto-refresh
    st_autorefresh = None

try:  # packet pages need Scapy (to decode stored frames); the flow dashboard does not
    from packet_filter import FILTER_HELP, FilterError, build_where
    from packet_inspector import (LINKTYPE_NAMES, flags_pretty, format_hexdump, layers_tree, parse_frame,
                                  transport_payload)
    from packet_store import PacketReader
    PACKET_UI_ERROR = None
except Exception as _exc:  # ImportError, or Scapy failing to initialise
    PACKET_UI_ERROR = f"{type(_exc).__name__}: {_exc}"

try:  # TShark-backed view (results come from the separate dissection worker; nothing here runs TShark per rerun)
    from dissection_store import DissectionReader
    from tshark_dissector import TSharkUnavailable, check_filter_text, find_tshark
    from wireshark_component import build_detail, build_rows, wireshark_view
    TSHARK_UI_ERROR = None
except Exception as _exc2:
    TSHARK_UI_ERROR = f"{type(_exc2).__name__}: {_exc2}"

st.set_page_config(
    page_title="AI-NIDS | Network Intrusion Detection",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================================
# Configuration (kept identical to the existing project)
# ============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent
CSV_PATH = PROJECT_ROOT / "live_ids" / "live_predictions.csv"
REFRESH_MS = 3000
THRESHOLD = 0.65            # deployed decision threshold
LOW_MAX = 0.30              # low risk: p < 0.30 ; medium: 0.30 <= p < 0.65 ; high: p >= 0.65
STALE_AFTER_S = 120         # CSV not written for this long -> "stale"
MODEL_FEATURES = 48

PACKET_DIR = Path(os.environ.get("AI_NIDS_PACKET_DIR", PROJECT_ROOT / "live_ids" / "packets"))

MODE_LIVE, MODE_PACKETS, MODE_FLOW, MODE_DEMO = (
    "Live Monitor", "Packet Inspector", "Flow Investigation", "Demo Analytics")
MODES = [MODE_LIVE, MODE_PACKETS, MODE_FLOW, MODE_DEMO]

# Column names exactly as written by live_ids.py
META_COLUMNS = ["timestamp", "src_ip", "src_port", "dst_ip", "dst_port",
                "protocol", "attack_probability", "prediction", "label"]
DURATION_COLUMN = "Flow Duration"            # microseconds (NOT "flow_duration")
WANTED_COLUMNS = set(META_COLUMNS) | {DURATION_COLUMN}

RED, AMBER, GREEN = "#ef4444", "#f59e0b", "#22c55e"
CYAN, BLUE, GREY = "#22d3ee", "#3b82f6", "#64748b"
TEXT, MUTED, GRID = "#e6edf7", "#8fa0b8", "#1e2b42"

# ----------------------------------------------------------------------------
# Recorded evaluation results (static, supplied by the project team)
# ----------------------------------------------------------------------------
DEPLOYED_METRICS = [("Accuracy", "58.92%"), ("Precision", "53.11%"), ("Recall", "0.0325%"),
                    ("F1 score", "0.065%"), ("ROC-AUC", "71.23%"), ("PR-AUC", "67.44%")]
CONFUSION = {"tn": 414239, "fp": 83, "fn": 288829, "tp": 94}
EXPERIMENTAL_METRICS = [("Attack precision", "61%"), ("Attack recall", "83%"), ("F1 score", "70%"),
                        ("Accuracy", "88%"), ("Benign pass rate", "88.70%")]

# ============================================================================
# Styling
# ============================================================================
CSS = """
<style>
:root{--bg:#0b1220;--panel:#111a2b;--panel2:#0e1626;--border:#223049;--text:#e6edf7;--muted:#8fa0b8;
--red:#ef4444;--amber:#f59e0b;--green:#22c55e;--cyan:#22d3ee;--blue:#3b82f6;}
[data-testid="stAppViewContainer"]{background:var(--bg);color:var(--text);}
[data-testid="stHeader"]{background:transparent;}
[data-testid="stSidebar"]{background:#09101c;border-right:1px solid var(--border);}
.block-container{padding-top:1.3rem;padding-bottom:2rem;max-width:1600px;}
footer{visibility:hidden;}
[data-testid="stAppViewContainer"] label,[data-testid="stSidebar"] label{color:var(--muted)!important;font-size:.78rem;}
[data-baseweb="input"],[data-baseweb="select"]>div{background:#0e1626!important;border-color:var(--border)!important;}
[data-baseweb="input"] input,[data-baseweb="select"] *{color:var(--text)!important;}
div[data-testid="stVerticalBlockBorderWrapper"]{border-color:var(--border)!important;background:var(--panel2);border-radius:8px;}
button[data-baseweb="tab"]{color:var(--muted);font-weight:600;font-size:.9rem;}
button[data-baseweb="tab"][aria-selected="true"]{color:var(--text);}
[data-baseweb="tab-highlight"]{background:var(--cyan)!important;}
[data-baseweb="tab-border"]{background:var(--border)!important;}
hr{border-color:var(--border);margin:.8rem 0;}

div[data-testid="stButton"] button,div[data-testid="stDownloadButton"] button{background:#16233b;color:var(--text);border:1px solid var(--border);}
div[data-testid="stButton"] button:hover,div[data-testid="stDownloadButton"] button:hover{border-color:var(--cyan);color:#fff;}
div[data-testid="stButton"] button:disabled,div[data-testid="stDownloadButton"] button:disabled{opacity:.45;}
.brand{font-size:1.35rem;font-weight:800;letter-spacing:.04em;color:var(--text);}
.brand span{color:var(--cyan);}
.brand-sub{color:var(--muted);font-size:.74rem;margin-top:-2px;letter-spacing:.02em;}
.side-h{color:var(--muted);font-size:.68rem;font-weight:700;letter-spacing:.1em;text-transform:uppercase;margin:1rem 0 .35rem;}
.side-card{background:var(--panel);border:1px solid var(--border);border-radius:6px;padding:.6rem .75rem;
font-size:.8rem;color:var(--text);line-height:1.55;}
.side-card .k{color:var(--muted);}

.hdr{display:flex;flex-wrap:wrap;align-items:flex-end;justify-content:space-between;gap:1rem;
border-bottom:1px solid var(--border);padding-bottom:.8rem;margin-bottom:.9rem;}
.hdr-title{font-size:1.55rem;font-weight:750;color:var(--text);line-height:1.2;}
.hdr-title small{display:block;font-size:.78rem;font-weight:500;color:var(--muted);margin-top:.25rem;max-width:760px;}
.hdr-meta{display:flex;flex-wrap:wrap;gap:.5rem 1.4rem;font-size:.76rem;color:var(--muted);align-items:center;}
.hdr-meta b{color:var(--text);font-weight:600;}

.pill{display:inline-block;padding:.18rem .6rem;border-radius:4px;font-size:.7rem;font-weight:700;letter-spacing:.06em;border:1px solid;}
.pill-live{color:#4ade80;border-color:#166534;background:#0d2a1a;}
.pill-stale{color:#fbbf24;border-color:#92400e;background:#2a1d08;}
.pill-wait{color:#7dd3fc;border-color:#1e4a6b;background:#0c2233;}
.pill-error{color:#f87171;border-color:#991b1b;background:#2a0e0e;}
.pill-demo{color:#fbbf24;border-color:#b45309;background:#2a1d08;}
.pill-mode{color:var(--text);border-color:var(--border);background:#16223a;}
.chip{display:inline-block;margin-left:.6rem;padding:.08rem .45rem;border-radius:3px;font-size:.62rem;font-weight:700;
letter-spacing:.07em;vertical-align:middle;color:#fbbf24;border:1px dashed #b45309;background:#2a1d08;}
.chip-exp{color:#c4b5fd;border-color:#6d28d9;background:#1e1536;}
.chip-dep{color:#7dd3fc;border-color:#1e4a6b;background:#0c2233;}

.notice{border:1px solid var(--border);border-left:4px solid var(--cyan);background:var(--panel);
border-radius:6px;padding:.65rem .9rem;margin:.4rem 0 .8rem;font-size:.85rem;color:var(--text);line-height:1.5;}
.notice b{color:#fff;}
.notice-demo{border-left-color:var(--amber);background:#241b0a;}
.notice-warn{border-left-color:var(--amber);}
.notice-danger{border-left-color:var(--red);background:#240f12;}
.notice-exp{border-left-color:#8b5cf6;background:#1a1330;}
.notice-info{border-left-color:var(--cyan);}

.kpi{background:var(--panel);border:1px solid var(--border);border-left:3px solid var(--cyan);border-radius:6px;
padding:.7rem .85rem;min-height:104px;}
.kpi-red{border-left-color:var(--red);}.kpi-green{border-left-color:var(--green);}
.kpi-amber{border-left-color:var(--amber);}.kpi-cyan{border-left-color:var(--cyan);}
.kpi-exp{border-left-color:#8b5cf6;}
.kpi-label{color:var(--muted);font-size:.68rem;font-weight:700;letter-spacing:.07em;text-transform:uppercase;}
.kpi-value{color:var(--text);font-size:1.7rem;font-weight:750;line-height:1.25;font-variant-numeric:tabular-nums;}
.kpi-sub{color:var(--muted);font-size:.7rem;line-height:1.35;}
.kpi-crit .kpi-value{color:#f87171;}

.sec{margin:1.1rem 0 .4rem;}
.sec-title{font-size:1.02rem;font-weight:700;color:var(--text);}
.sec-sub{font-size:.78rem;color:var(--muted);margin-top:.1rem;}
.empty{border:1px dashed var(--border);border-radius:6px;padding:1.4rem .8rem;text-align:center;color:var(--muted);
font-size:.82rem;background:var(--panel2);}
.small{color:var(--muted);font-size:.76rem;line-height:1.5;}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


# ============================================================================
# Small streamlit-version-tolerant helpers
# ============================================================================
def show_chart(fig: go.Figure, key: str) -> None:
    try:
        has_width = "width" in inspect.signature(st.plotly_chart).parameters
    except (TypeError, ValueError):
        has_width = False
    config = {"displayModeBar": False}
    if has_width:
        st.plotly_chart(fig, width="stretch", config=config, key=key)
    else:
        st.plotly_chart(fig, use_container_width=True, config=config, key=key)


def show_table(data, config=None, height=None) -> None:
    kwargs = {"hide_index": True}
    if config:
        kwargs["column_config"] = config
    if height:
        kwargs["height"] = height
    try:
        st.dataframe(data, width="stretch", **kwargs)
    except Exception:  # older Streamlit without width="stretch"
        st.dataframe(data, use_container_width=True, **kwargs)


def panel():
    try:
        return st.container(border=True)
    except TypeError:
        return st.container()


def section(title: str, subtitle: str = "", demo: bool = False, chip: str = "") -> None:
    chips = '<span class="chip">SYNTHETIC DEMO DATA</span>' if demo else ""
    chips += chip
    sub = f'<div class="sec-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(f'<div class="sec"><div class="sec-title">{escape(title)}{chips}</div>{sub}</div>',
                unsafe_allow_html=True)


def notice(html_body: str, tone: str = "info") -> None:
    st.markdown(f'<div class="notice notice-{tone}">{html_body}</div>', unsafe_allow_html=True)


def empty_state(message: str) -> None:
    st.markdown(f'<div class="empty">{message}</div>', unsafe_allow_html=True)


def humanize_age(seconds: float) -> str:
    s = max(0, int(seconds))
    if s < 60:
        return f"{s} s"
    if s < 3600:
        return f"{s // 60} min {s % 60} s"
    if s < 86400:
        return f"{s // 3600} h {(s % 3600) // 60} min"
    return f"{s // 86400} d {(s % 86400) // 3600} h"


def format_duration(us) -> str:
    """Flow Duration is stored in microseconds by the flow builder."""
    if pd.isna(us):
        return ""
    us = float(us)
    if us < 1_000:
        return f"{us:.0f} µs"
    if us < 1_000_000:
        return f"{us / 1_000:.1f} ms"
    if us < 60_000_000:
        return f"{us / 1_000_000:.2f} s"
    return f"{us / 60_000_000:.1f} min"


# ============================================================================
# Data loading and normalisation
# ============================================================================
NORMAL_COLUMNS = ["ts", "src_ip", "src_port", "dst_ip", "dst_port", "protocol",
                   "duration_us", "prob", "prob_pct", "pred", "pred_label", "csv_label"]


def normalize_frame(raw: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Map the raw CSV to a fixed set of columns; never fails on missing columns.

    Returns (frame, ignored_rows). Rows whose prediction cannot be determined
    (e.g. a partially written last line) are ignored and counted.
    """
    raw = raw.copy()
    raw.columns = [str(c).strip() for c in raw.columns]
    n = len(raw)

    def col(name):
        if name in raw.columns:
            return raw[name]
        return pd.Series([pd.NA] * n, index=raw.index, dtype="object")

    pred = pd.to_numeric(col("prediction"), errors="coerce")
    label_up = col("label").astype("string").str.strip().str.upper()
    from_label = np.select(
        [(label_up == "ATTACK").fillna(False).to_numpy(dtype=bool),
         (label_up == "BENIGN").fillna(False).to_numpy(dtype=bool)],
        [1.0, 0.0], default=np.nan)
    pred = pred.fillna(pd.Series(from_label, index=raw.index))
    keep = pred.isin([0.0, 1.0])
    ignored = int((~keep).sum())
    pred = pred[keep].astype(int)

    try:
        ts = pd.to_datetime(col("timestamp")[keep], errors="coerce", format="mixed")
    except (TypeError, ValueError):  # older pandas
        ts = pd.to_datetime(col("timestamp")[keep], errors="coerce")

    def text(name):
        return col(name)[keep].astype("string").str.strip()

    def port(name):
        return pd.to_numeric(col(name)[keep], errors="coerce").round().astype("Int64")

    prob = pd.to_numeric(col("attack_probability")[keep], errors="coerce").astype(float)
    out = pd.DataFrame({
        "ts": ts,
        "src_ip": text("src_ip"), "src_port": port("src_port"),
        "dst_ip": text("dst_ip"), "dst_port": port("dst_port"),
        "protocol": text("protocol"),
        "duration_us": pd.to_numeric(col(DURATION_COLUMN)[keep], errors="coerce").astype(float),
        "prob": prob, "prob_pct": prob * 100.0,
        "pred": pred, "pred_label": np.where(pred == 1, "ATTACK", "BENIGN"),
        "csv_label": text("label"),
    })
    return out.reset_index(drop=True)[NORMAL_COLUMNS], ignored


def empty_frame() -> pd.DataFrame:
    return normalize_frame(pd.DataFrame())[0]


@st.cache_data(show_spinner=False)
def _read_live_csv(path_str: str, mtime_ns: int, size: int) -> dict:
    """Cached by (path, mtime, size) so unchanged files are not re-parsed every 3 s."""
    try:
        raw = pd.read_csv(path_str, usecols=lambda c: str(c).strip() in WANTED_COLUMNS,
                          on_bad_lines="skip", low_memory=False, encoding_errors="replace")
    except pd.errors.EmptyDataError:
        return {"status": "empty", "message": "The CSV file is empty (no header yet).",
                "frame": empty_frame(), "ignored": 0}
    except Exception as exc:  # malformed / unreadable / being replaced
        return {"status": "error", "message": f"{type(exc).__name__}: {str(exc)[:200]}",
                "frame": empty_frame(), "ignored": 0}
    if raw.empty:
        return {"status": "empty", "message": "The CSV has a header but no scored flows yet.",
                "frame": empty_frame(), "ignored": 0}
    frame, ignored = normalize_frame(raw)
    if frame.empty:
        return {"status": "empty",
                "message": f"The CSV has {ignored:,} row(s) but none with a usable prediction.",
                "frame": frame, "ignored": ignored}
    return {"status": "ok", "message": "", "frame": frame, "ignored": ignored}


def load_live_feed(path: Path) -> dict:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return {"status": "missing", "message": "Live prediction CSV not found.",
                "frame": empty_frame(), "ignored": 0, "mtime": None}
    except OSError as exc:
        return {"status": "error", "message": f"{type(exc).__name__}: {exc}",
                "frame": empty_frame(), "ignored": 0, "mtime": None}
    result = dict(_read_live_csv(str(path), stat.st_mtime_ns, stat.st_size))
    result["mtime"] = stat.st_mtime
    return result


@st.cache_data(show_spinner=False)
def demo_frame() -> pd.DataFrame:
    """SYNTHETIC data for layout preview. Fixed seed, fictional 2000-01-01 date and
    RFC 5737 documentation IP ranges so it cannot be mistaken for real traffic."""
    rng = np.random.default_rng(2000)
    n = 1500
    start = pd.Timestamp("2000-01-01 09:00:00")
    ts = start + pd.to_timedelta(np.sort(rng.integers(0, 3 * 3600, n)), unit="s")
    kind = rng.choice(["benign", "suspicious", "attack"], size=n, p=[0.86, 0.08, 0.06])
    prob = np.where(kind == "benign", rng.beta(1.2, 22, n),
                    np.where(kind == "suspicious", rng.uniform(0.30, 0.649, n),
                             rng.uniform(0.65, 0.995, n)))
    pred = (prob >= THRESHOLD).astype(int)
    attackers = [f"198.51.100.{i}" for i in (7, 23, 41, 88, 130)]
    clients = [f"192.0.2.{i}" for i in range(10, 90)]
    servers = [f"203.0.113.{i}" for i in (5, 10, 20, 50)]
    src = np.where(pred == 1, rng.choice(attackers, n), rng.choice(clients, n))
    dst_port = np.where(pred == 1, rng.choice([22, 80, 445, 3389, 8080], n),
                        rng.choice([53, 80, 123, 443, 993], n))
    raw = pd.DataFrame({
        "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
        "src_ip": src, "src_port": rng.integers(1025, 65535, n),
        "dst_ip": rng.choice(servers, n), "dst_port": dst_port,
        "protocol": rng.choice(["TCP", "UDP", "ICMP"], n, p=[0.78, 0.2, 0.02]),
        "attack_probability": prob, "prediction": pred,
        "label": np.where(pred == 1, "ATTACK", "BENIGN"),
        DURATION_COLUMN: np.exp(rng.normal(11, 2.5, n)).astype(int),
    })
    return normalize_frame(raw)[0]


# ============================================================================
# Feed state and statistics
# ============================================================================
def compute_feed_state(demo: bool, res: dict | None, now: float) -> dict:
    if demo:
        return {"key": "demo", "label": "DEMO MODE", "tone": "demo",
                "detail": "Synthetic data. Not real traffic."}
    status = res["status"]
    if status == "missing":
        return {"key": "waiting", "label": "WAITING FOR DATA", "tone": "wait",
                "detail": "The live CSV does not exist yet. Run the capture script separately "
                          "(live_ids.py, with --csv pointing at the path shown in the sidebar)."}
    if status == "empty":
        return {"key": "waiting", "label": "WAITING FOR DATA", "tone": "wait",
                "detail": f"{res['message']} Flows are written only when they complete or expire."}
    if status == "error":
        return {"key": "error", "label": "CSV READ FAILURE", "tone": "error",
                "detail": f"Could not read the live CSV ({res['message']}). It may be mid-write; "
                          "the dashboard will retry on the next refresh."}
    age = now - res["mtime"]
    if age <= STALE_AFTER_S:
        return {"key": "live", "label": "LIVE FEED ACTIVE", "tone": "live",
                "detail": f"CSV last written {humanize_age(age)} ago."}
    return {"key": "stale", "label": "FEED STALE", "tone": "stale",
            "detail": f"No new flows written for {humanize_age(age)}. The capture process may be "
                      "stopped, or no flows have expired since. Data below is historical."}


def compute_stats(df: pd.DataFrame) -> dict:
    total = len(df)
    attacks = int((df["pred"] == 1).sum())
    prob = df["prob"].dropna()
    return {
        "total": total, "attacks": attacks, "benign": total - attacks,
        "attack_pct": attacks / total * 100 if total else None,
        "high_risk": int((prob >= THRESHOLD).sum()),
        "mean_prob": float(prob.mean()) if len(prob) else None,
        "n_prob": int(len(prob)), "n_ts": int(df["ts"].notna().sum()),
    }


# ============================================================================
# Charts
# ============================================================================
def style_fig(fig: go.Figure, title: str, demo: bool, height: int = 300) -> go.Figure:
    suffix = ' <span style="color:#fbbf24;font-size:11px">· SYNTHETIC DEMO DATA</span>' if demo else ""
    fig.update_layout(
        title=dict(text=f"<b>{title}</b>{suffix}", font=dict(size=13, color=TEXT), x=0, xanchor="left"),
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=MUTED, size=11), height=height, margin=dict(t=44, b=34, l=10, r=10),
        legend=dict(orientation="h", y=-0.2, x=0, font=dict(size=10)),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    return fig


def chart_composition(stats: dict, demo: bool):
    if not stats["total"]:
        return None
    fig = go.Figure(go.Pie(
        labels=["Predicted benign", "Predicted attack"], values=[stats["benign"], stats["attacks"]],
        hole=0.66, marker=dict(colors=[GREEN, RED], line=dict(color="#0b1220", width=2)),
        textinfo="percent", sort=False, hovertemplate="%{label}: %{value:,} flows<extra></extra>"))
    fig.add_annotation(text=f"<b>{stats['total']:,}</b><br><span style='font-size:10px'>flows</span>",
                       showarrow=False, font=dict(size=18, color=TEXT))
    return style_fig(fig, "Benign vs attack (predicted)", demo)


def chart_probability(df: pd.DataFrame, demo: bool, log_y: bool):
    d = df.dropna(subset=["prob"])
    if d.empty:
        return None
    fig = go.Figure()
    for lab, colour in (("BENIGN", GREEN), ("ATTACK", RED)):
        sub = d[d["pred_label"] == lab]
        if len(sub):
            fig.add_trace(go.Histogram(x=sub["prob"], name=f"Predicted {lab.lower()}", marker_color=colour,
                                       xbins=dict(start=0, end=1.05, size=0.05)))
    fig.update_layout(barmode="stack", bargap=0.04)
    fig.add_vline(x=THRESHOLD, line_dash="dash", line_color=AMBER,
                  annotation_text=f"threshold {THRESHOLD:.2f}", annotation_font_color=AMBER,
                  annotation_position="top")
    fig.update_xaxes(range=[0, 1.05], title_text="Attack probability")
    fig.update_yaxes(title_text="Flows (log)" if log_y else "Flows", type="log" if log_y else "linear")
    return style_fig(fig, "Attack probability distribution", demo)


def chart_risk_bands(df: pd.DataFrame, demo: bool):
    p = df["prob"].dropna()
    if p.empty:
        return None
    counts = [int((p < LOW_MAX).sum()), int(((p >= LOW_MAX) & (p < THRESHOLD)).sum()),
              int((p >= THRESHOLD).sum())]
    labels = [f"Low (< {LOW_MAX:.2f})", f"Medium ({LOW_MAX:.2f} to < {THRESHOLD:.2f})",
              f"High (≥ {THRESHOLD:.2f})"]
    fig = go.Figure(go.Bar(
        x=labels, y=counts, marker_color=[GREEN, AMBER, RED],
        text=[f"{c:,}<br>{c / len(p):.1%}" for c in counts], textposition="outside", cliponaxis=False))
    fig.update_yaxes(title_text="Flows", range=[0, max(counts) * 1.25 if max(counts) else 1])
    return style_fig(fig, "Risk-band distribution", demo)


def pick_bin(span_seconds: float) -> str:
    for freq, secs in (("10s", 10), ("30s", 30), ("1min", 60), ("5min", 300), ("15min", 900),
                       ("1h", 3600), ("6h", 21600)):
        if span_seconds / secs <= 90:
            return freq
    return "1D"


def chart_timeline(df: pd.DataFrame, demo: bool):
    d = df.dropna(subset=["ts"])
    if d.empty:
        return None
    span = (d["ts"].max() - d["ts"].min()).total_seconds()
    freq = pick_bin(span)
    grouped = (d.groupby([d["ts"].dt.floor(freq), "pred_label"]).size().unstack(fill_value=0)
               .reindex(columns=["BENIGN", "ATTACK"], fill_value=0))
    fig = go.Figure()
    fig.add_trace(go.Bar(x=grouped.index, y=grouped["BENIGN"], name="Predicted benign", marker_color=GREEN))
    fig.add_trace(go.Bar(x=grouped.index, y=grouped["ATTACK"], name="Predicted attack", marker_color=RED))
    fig.update_layout(barmode="stack", bargap=0.1)
    fig.update_yaxes(title_text=f"Scored flows per {freq}")
    return style_fig(fig, "Scored flows over time (by flow end time)", demo)


def chart_protocols(df: pd.DataFrame, demo: bool):
    d = df.dropna(subset=["protocol"])
    if d.empty:
        return None
    top = d["protocol"].value_counts().head(8).index
    g = (d[d["protocol"].isin(top)].groupby(["protocol", "pred_label"]).size().unstack(fill_value=0)
         .reindex(columns=["BENIGN", "ATTACK"], fill_value=0))
    g = g.loc[g.sum(axis=1).sort_values().index]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=g.index.astype(str), x=g["BENIGN"], orientation="h", name="Predicted benign",
                         marker_color=GREEN))
    fig.add_trace(go.Bar(y=g.index.astype(str), x=g["ATTACK"], orientation="h", name="Predicted attack",
                         marker_color=RED))
    fig.update_layout(barmode="stack")
    fig.update_xaxes(title_text="Flows")
    return style_fig(fig, "Protocol distribution", demo)


def chart_top(df: pd.DataFrame, column: str, title: str, colour: str, demo: bool):
    d = df.dropna(subset=[column])
    if d.empty:
        return None
    counts = d[column].astype(str).value_counts().head(8).iloc[::-1]
    fig = go.Figure(go.Bar(y=counts.index, x=counts.values, orientation="h", marker_color=colour,
                           text=[f"{v:,}" for v in counts.values], textposition="outside", cliponaxis=False))
    fig.update_xaxes(range=[0, counts.max() * 1.2])
    return style_fig(fig, title, demo, height=270)


def chart_confusion() -> go.Figure:
    tn, fp, fn, tp = (CONFUSION[k] for k in ("tn", "fp", "fn", "tp"))
    row_tot = (tn + fp, fn + tp)
    cells = [[tn, fp], [fn, tp]]
    names = [["TN", "FP"], ["FN", "TP"]]
    text = [[f"<b>{names[i][j]}: {cells[i][j]:,}</b><br>{cells[i][j] / row_tot[i]:.4%} of actual "
             f"{'benign' if i == 0 else 'attack'}" for j in range(2)] for i in range(2)]
    fig = go.Figure(go.Heatmap(
        z=[[0, 1], [2, 3]], zmin=0, zmax=3, showscale=False, text=text, texttemplate="%{text}",
        x=["Predicted BENIGN", "Predicted ATTACK"], y=["Actual BENIGN", "Actual ATTACK"],
        colorscale=[[0, "#14532d"], [0.167, "#14532d"], [0.167, "#78350f"], [0.5, "#78350f"],
                    [0.5, "#7f1d1d"], [0.833, "#7f1d1d"], [0.833, "#14532d"], [1, "#14532d"]],
        xgap=3, ygap=3, hoverinfo="skip", textfont=dict(size=13, color="#fff")))
    fig.update_yaxes(autorange="reversed")
    return style_fig(fig, "Confusion matrix · recorded offline Friday holdout", False, height=340)


# ============================================================================
# Tables, filters and exports
# ============================================================================
def display_frame(d: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=d.index)
    if d["ts"].notna().any():
        out["Time"] = d["ts"]
    out["Prediction"] = d["pred_label"]
    out["Attack Prob."] = d["prob_pct"]
    for src, name in (("src_ip", "Source IP"), ("src_port", "Src Port"), ("dst_ip", "Destination IP"),
                      ("dst_port", "Dst Port"), ("protocol", "Protocol")):
        if d[src].notna().any():
            out[name] = d[src]
    if d["duration_us"].notna().any():
        out["Flow Duration"] = d["duration_us"].map(format_duration)
    if d["csv_label"].notna().any():
        out["Label"] = d["csv_label"]
    return out


def table_config(columns) -> dict:
    cfg = {
        "Time": st.column_config.DatetimeColumn("Time", format="YYYY-MM-DD HH:mm:ss"),
        "Attack Prob.": st.column_config.ProgressColumn("Attack Prob.", min_value=0, max_value=100,
                                                        format="%.1f%%"),
        "Src Port": st.column_config.NumberColumn("Src Port", format="%d"),
        "Dst Port": st.column_config.NumberColumn("Dst Port", format="%d"),
    }
    return {k: v for k, v in cfg.items() if k in columns}


def style_predictions(frame: pd.DataFrame):
    def colour(v):
        return {"ATTACK": "color:#f87171;font-weight:700", "BENIGN": "color:#4ade80"}.get(v, "")
    try:
        styler = frame.style
        apply = styler.map if hasattr(styler, "map") else styler.applymap
        return apply(colour, subset=["Prediction"])
    except Exception:
        return frame


def render_flow_table(d: pd.DataFrame) -> None:
    frame = display_frame(d)
    show_table(style_predictions(frame), config=table_config(frame.columns), height=min(620, 38 + 35 * len(frame)))


def export_csv(d: pd.DataFrame) -> bytes:
    out = pd.DataFrame({
        "timestamp": d["ts"].dt.strftime("%Y-%m-%d %H:%M:%S"),
        "src_ip": d["src_ip"], "src_port": d["src_port"], "dst_ip": d["dst_ip"], "dst_port": d["dst_port"],
        "protocol": d["protocol"], "Flow Duration": d["duration_us"],
        "attack_probability": d["prob"], "prediction": d["pred_label"], "label": d["csv_label"],
    })
    return out.dropna(axis=1, how="all").to_csv(index=False).encode("utf-8")


def render_filters(df: pd.DataFrame, prefix: str, variant: str) -> dict:
    """variant 'alerts' = IP filters, 'flows' = free-text search."""
    protocols = sorted(df["protocol"].dropna().unique().tolist()) if len(df) else []
    pkey = f"{prefix}_proto"
    if pkey in st.session_state:  # drop selections that no longer exist in the data
        st.session_state[pkey] = [p for p in st.session_state[pkey] if p in protocols]
    pred_opts = ["ATTACK", "BENIGN", "ALL"]
    pred_fmt = {"ATTACK": "Predicted ATTACK", "BENIGN": "Predicted BENIGN", "ALL": "All flows"}
    default_idx = 0 if variant == "alerts" else 2
    spec = {"src": "", "dst": "", "search": ""}
    r1 = st.columns([1.5, 1, 1.3])
    r2 = st.columns([1.2, 1.2, 1, 1])
    spec["pred"] = r1[0].radio("Prediction type", pred_opts, index=default_idx, horizontal=True,
                               format_func=pred_fmt.get, key=f"{prefix}_pred")
    spec["min_prob"] = r1[1].slider("Minimum attack probability", 0.0, 1.0, 0.0, 0.01, key=f"{prefix}_minp")
    spec["protocols"] = r1[2].multiselect("Protocol", protocols, key=pkey, placeholder="All protocols")
    if variant == "alerts":
        spec["src"] = r2[0].text_input("Source IP contains", key=f"{prefix}_src")
        spec["dst"] = r2[1].text_input("Destination IP contains", key=f"{prefix}_dst")
    else:
        spec["search"] = r2[0].text_input("Search (IP, port, protocol, prediction)", key=f"{prefix}_search")
        r2[1].empty()
    spec["sort"] = r2[2].selectbox("Order", ["Newest first", "Highest probability first"], key=f"{prefix}_sort")
    spec["limit"] = r2[3].selectbox("Rows to show", [50, 100, 250, 500, 1000],
                                    index=1 if variant == "flows" else 2, key=f"{prefix}_limit")
    return spec


def apply_filters(df: pd.DataFrame, spec: dict) -> pd.DataFrame:
    out = df
    if spec["pred"] == "ATTACK":
        out = out[out["pred"] == 1]
    elif spec["pred"] == "BENIGN":
        out = out[out["pred"] == 0]
    if spec["min_prob"] > 0:
        out = out[out["prob"] >= spec["min_prob"]]
    if spec["protocols"]:
        out = out[out["protocol"].isin(spec["protocols"])]
    for key, column in (("src", "src_ip"), ("dst", "dst_ip")):
        q = (spec.get(key) or "").strip()
        if q:
            out = out[out[column].astype("string").str.contains(q, case=False, regex=False, na=False)]
    q = (spec.get("search") or "").strip().lower()
    if q and len(out):
        hay = (out["src_ip"].fillna("") + " " + out["src_port"].astype("string").fillna("") + " "
               + out["dst_ip"].fillna("") + " " + out["dst_port"].astype("string").fillna("") + " "
               + out["protocol"].fillna("") + " " + out["pred_label"].astype("string")).str.lower()
        out = out[hay.str.contains(q, regex=False, na=False)]
    if spec["sort"] == "Newest first":
        return out.iloc[::-1]  # CSV is append-only: later rows are newer
    return out.sort_values("prob", ascending=False, na_position="last", kind="stable")


# ============================================================================
# Page sections
# ============================================================================
def render_sidebar(fs: dict | None, res: dict | None, demo: bool, now: float,
                   pstat: dict | None = None, cstate: dict | None = None, tstat=None) -> None:
    packet_mode = fs is None
    sb = st.sidebar
    sb.markdown('<div class="brand">AI<span>-</span>NIDS</div>'
                '<div class="brand-sub">Network Intrusion Detection System</div>', unsafe_allow_html=True)
    sb.markdown('<div class="side-h">Navigation</div>', unsafe_allow_html=True)
    sb.radio("Dashboard mode", MODES, key="view_mode", label_visibility="collapsed")
    if demo:
        sb.markdown('<div class="notice notice-demo" style="font-size:.76rem"><b>SYNTHETIC DATA</b><br>'
                    'Demo Analytics shows fabricated flows for layout preview only. '
                    'Nothing here is real traffic or real model output.</div>', unsafe_allow_html=True)
    if packet_mode:
        sb.markdown('<div class="side-h">Packet store</div>', unsafe_allow_html=True)
        sb.code(str(PACKET_DIR), language=None)
        sb.markdown('<div class="side-h">Capture status</div>', unsafe_allow_html=True)
        sb.markdown(f'<div class="side-card"><span class="pill pill-{cstate["tone"]}">{cstate["label"]}</span>'
                    f'<div class="k" style="margin-top:.4rem">{escape(cstate["detail"])}</div></div>', unsafe_allow_html=True)
        if pstat:
            ret = json.loads(pstat["retention"]) if pstat.get("retention") else {}
            sb.markdown('<div class="side-h">Retention</div>', unsafe_allow_html=True)
            sb.markdown(f'<div class="side-card"><span class="k">Raw bytes</span> {escape(str(ret.get("payload_mode", "?")))}<br>'
                        f'<span class="k">Packet limit</span> {ret.get("max_packets", "?"):,}<br>'
                        f'<span class="k">Interface / source</span> {escape(str(pstat.get("iface", "?")))}<br>'
                        f'<span class="k">BPF filter</span> {escape(str(pstat.get("bpf_filter") or "(none)"))}</div>',
                        unsafe_allow_html=True)
        if tstat:
            tsx, dmx = tstat
            sb.markdown('<div class="side-h">TShark (Wireshark engine)</div>', unsafe_allow_html=True)
            if tsx["ok"]:
                wk = (f'worker {escape(str(dmx.get("state", "?")))}, {escape(str(dmx.get("dissected", 0)))} dissected'
                      if dmx else "worker not started")
                sb.markdown(f'<div class="side-card"><span class="pill pill-live">AVAILABLE</span><br>'
                            f'<span class="k">Version</span> {escape(tsx["version"])}<br>'
                            f'<span class="k">Path</span> {escape(tsx["path"])}<br><span class="k">Dissection</span> {wk}</div>',
                            unsafe_allow_html=True)
            else:
                sb.markdown('<div class="side-card"><span class="pill pill-error">NOT FOUND</span><div class="k" '
                            'style="margin-top:.4rem">Install: <code>brew install wireshark</code>, or set '
                            '<code>AI_NIDS_TSHARK</code>. Capture and flow IDS are unaffected.</div></div>', unsafe_allow_html=True)
        sb.markdown('<div class="side-h">Refresh</div>', unsafe_allow_html=True)
        sb.markdown(f'<div class="side-card"><span class="k">Dashboard rendered</span> '
                    f'{datetime.fromtimestamp(now).strftime("%H:%M:%S")}<br>Auto-refresh every 3 s while following</div>',
                    unsafe_allow_html=True)
        sb.caption("Read-only console. Capture runs separately (live_ids.py); nothing here can start or stop it.")
        return
    sb.markdown('<div class="side-h">Live prediction CSV</div>', unsafe_allow_html=True)
    sb.code(str(CSV_PATH), language=None)
    sb.markdown('<div class="side-h">Feed status</div>', unsafe_allow_html=True)
    detail = escape(fs["detail"])
    sb.markdown(f'<div class="side-card"><span class="pill pill-{fs["tone"]}">{fs["label"]}</span>'
                f'<div class="k" style="margin-top:.4rem">{detail}</div></div>', unsafe_allow_html=True)
    sb.markdown('<div class="side-h">Deployed model</div>', unsafe_allow_html=True)
    sb.markdown(
        '<div class="side-card"><span class="k">Algorithm</span> Random Forest<br>'
        f'<span class="k">Pipeline</span> {MODEL_FEATURES}-feature flow pipeline<br>'
        f'<span class="k">Decision threshold</span> {THRESHOLD:.2f}<br>'
        '<span class="k">Scores</span> completed / expired flows</div>', unsafe_allow_html=True)
    sb.markdown('<div class="side-h">Refresh</div>', unsafe_allow_html=True)
    refresh = ("Auto-refresh every 3 s" if (not demo and st_autorefresh) else
               "Auto-refresh paused (static synthetic data)" if demo else "Auto-refresh unavailable "
               "(streamlit-autorefresh not installed)")
    sb.markdown(f'<div class="side-card"><span class="k">Dashboard rendered</span> '
                f'{datetime.fromtimestamp(now).strftime("%H:%M:%S")}<br>{refresh}</div>', unsafe_allow_html=True)
    sb.caption("Read-only console. Packet capture runs separately (live_ids.py); nothing in this sidebar "
               "can start or stop it. Optional CSV upload was removed because uploaded-file analysis is "
               "not implemented.")


def render_header(mode: str, fs: dict, df: pd.DataFrame, res: dict | None, now: float) -> None:
    demo = fs["key"] == "demo"
    if demo:
        last_flow = "synthetic timeline (fictional date)"
        written = "n/a (synthetic)"
    else:
        last_flow = (df["ts"].max().strftime("%Y-%m-%d %H:%M:%S")
                     if len(df) and df["ts"].notna().any() else "none yet")
        written = (f"{humanize_age(now - res['mtime'])} ago" if res and res.get("mtime") else "none yet")
    st.markdown(f"""
<div class="hdr">
  <div class="hdr-title">AI-NIDS &nbsp;/&nbsp; Network Intrusion Detection System
    <small>Monitors bidirectional network flows captured with Scapy. Each completed or expired flow is scored
    by a Random Forest ({MODEL_FEATURES} flow features) and logged to a CSV that this dashboard reads.
    Scores are model predictions, not confirmed incidents.</small></div>
  <div class="hdr-meta">
    <span class="pill pill-mode">{escape(mode.upper())}</span>
    <span class="pill pill-{fs['tone']}">{fs['label']}</span>
    <span>Last flow scored: <b>{escape(last_flow)}</b></span>
    <span>CSV last written: <b>{escape(written)}</b></span>
  </div>
</div>""", unsafe_allow_html=True)


def render_status_notices(fs: dict, res: dict | None) -> None:
    key = fs["key"]
    if key == "demo":
        notice("<b>SYNTHETIC DEMONSTRATION DATA.</b> Every flow, probability, IP address and chart in "
               "Overview, Alert investigation and Recent flows is fabricated for layout preview "
               "(fixed random seed, fictional date, documentation-range IPs). It is not network "
               "traffic and not output from the IDS model. The Model evaluation tab is separate: it "
               "shows recorded offline results.", "demo")
    elif key in ("waiting", "error"):
        notice(f"<b>{fs['label']}.</b> {escape(fs['detail'])}", "danger" if key == "error" else "info")
    elif key == "stale":
        notice(f"<b>{fs['label']}.</b> {escape(fs['detail'])}", "warn")
    if res and res.get("ignored"):
        st.caption(f"{res['ignored']:,} incomplete or malformed CSV row(s) were ignored.")


def render_kpis(stats: dict, demo: bool) -> None:
    has = stats["total"] > 0
    dash = "—"
    cards = [
        ("Total scored flows", f"{stats['total']:,}", "Completed or expired flows, not packets", "cyan"),
        ("Predicted attacks", f"{stats['attacks']:,}" if has else dash,
         "Model output, not a confirmed compromise", "red"),
        ("Predicted benign", f"{stats['benign']:,}" if has else dash, "Model output (prediction = 0)", "green"),
        ("Predicted attack rate", f"{stats['attack_pct']:.2f}%" if has else dash,
         "Share of scored flows predicted as attack", "amber"),
        ("High-risk flows", f"{stats['high_risk']:,}" if has else dash,
         f"Attack probability ≥ {THRESHOLD:.2f}", "red"),
        ("Mean attack probability", f"{stats['mean_prob'] * 100:.2f}%" if stats["mean_prob"] is not None else dash,
         f"Over {stats['n_prob']:,} flows with a probability" if stats["n_prob"] else "No probability values", "amber"),
    ]
    section("Executive traffic overview", "Counts of model predictions on scored flows.", demo)
    for slot, (label, value, sub, tone) in zip(st.columns(6), cards):
        slot.markdown(f'<div class="kpi kpi-{tone}"><div class="kpi-label">{label}</div>'
                      f'<div class="kpi-value">{value}</div><div class="kpi-sub">{sub}</div></div>',
                      unsafe_allow_html=True)


def chart_or_empty(fig, key: str, message: str) -> None:
    if fig is None:
        empty_state(message)
    else:
        show_chart(fig, key)


def render_overview(df: pd.DataFrame, stats: dict, demo: bool) -> None:
    section("Traffic analytics", "Distributions are computed only from rows present in the CSV.", demo)
    c1, c2, c3 = st.columns([1, 1.4, 1.1])
    with c1, panel():
        chart_or_empty(chart_composition(stats, demo), "ch_comp", "No scored flows yet.")
    with c2, panel():
        log_y = st.toggle("Log scale (counts are heavily imbalanced)", value=False, key="prob_log")
        chart_or_empty(chart_probability(df, demo, log_y), "ch_prob", "No attack-probability values available.")
    with c3, panel():
        chart_or_empty(chart_risk_bands(df, demo), "ch_risk", "No attack-probability values available.")
    t1, t2 = st.columns([1.7, 1])
    with t1, panel():
        if stats["n_ts"] == 0:
            empty_state("Traffic over time unavailable: no valid timestamps in the data.")
        else:
            show_chart(chart_timeline(df, demo), "ch_time")
            bad = stats["total"] - stats["n_ts"]
            if bad:
                st.caption(f"{bad:,} flow(s) with a missing or invalid timestamp are excluded from this chart.")
    with t2, panel():
        chart_or_empty(chart_protocols(df, demo), "ch_proto", "Protocol information is not available in the data.")
    notice("<b>How to read these numbers.</b> Flows are scored when they complete or expire, so rows appear "
           "after a flow ends (live_ids.py defaults: 15 s idle / 120 s active timeout). A high attack "
           "probability is a model output, not proof that a host is compromised. In the recorded offline "
           "evaluation the deployed model detected almost none of the Friday attack flows (see Model "
           "evaluation), so <b>few or zero predicted attacks must not be read as a clean network</b>.",
           "warn")


def render_alerts(df: pd.DataFrame, demo: bool) -> None:
    section("Alert investigation", "Inspect flows the model predicted as ATTACK. Alerts are leads to "
            "verify, not confirmed incidents.", demo)
    if df.empty:
        empty_state("No scored flows to investigate yet.")
        return
    spec = render_filters(df, "alert", "alerts")
    hits = apply_filters(df, spec)
    m1, m2, m3 = st.columns(3)
    m1.markdown(f'<div class="small">Matching flows: <b style="color:#e6edf7">{len(hits):,}</b> of {len(df):,}</div>',
                unsafe_allow_html=True)
    if len(hits) == 0:
        empty_state("No flows match the current filters. Relax the filters to see results.")
        return
    top_src = chart_top(hits, "src_ip", "Top source IPs (filtered flows)", RED, demo)
    top_port = chart_top(hits, "dst_port", "Top destination ports (filtered flows)", AMBER, demo)
    if top_src is not None or top_port is not None:
        a, b = st.columns(2)
        with a, panel():
            chart_or_empty(top_src, "ch_topsrc", "Source IP not available.")
        with b, panel():
            chart_or_empty(top_port, "ch_topport", "Destination port not available.")
    shown = hits.head(spec["limit"])
    render_flow_table(shown)
    c1, c2 = st.columns([3, 1])
    c1.caption(f"Showing {len(shown):,} of {len(hits):,} matching flows. Flow Duration is converted "
               "from microseconds for display. A predicted attack does not prove a host is compromised.")
    c2.download_button("Download filtered results (CSV)", data=export_csv(hits), file_name="ai_nids_filtered_flows.csv",
                       mime="text/csv", key="dl_alerts")


def render_recent(df: pd.DataFrame, demo: bool) -> None:
    section("Recent network flows", "Each row is one scored flow (completed or expired), not an individual packet.",
            demo)
    if df.empty:
        empty_state("No scored flows yet.")
        return
    spec = render_filters(df, "flows", "flows")
    rows = apply_filters(df, spec)
    if rows.empty:
        empty_state("No flows match the current search and filters.")
        return
    shown = rows.head(spec["limit"])
    render_flow_table(shown)
    st.caption(f"Showing {len(shown):,} of {len(rows):,} matching flows ({len(df):,} total in the feed). "
               "Missing optional columns are simply omitted from the table.")


def metric_cards(items, tone: str, critical: str = "") -> None:
    for slot, (label, value) in zip(st.columns(len(items)), items):
        crit = " kpi-crit" if label == critical else ""
        t = "red" if crit else tone
        slot.markdown(f'<div class="kpi kpi-{t}{crit}"><div class="kpi-label">{label}</div>'
                      f'<div class="kpi-value">{value}</div></div>', unsafe_allow_html=True)


def render_evaluation() -> None:
    tn, fp, fn, tp = (CONFUSION[k] for k in ("tn", "fp", "fn", "tp"))
    attacks, total = tp + fn, tn + fp + fn + tp
    baseline = (tn + fp) / total
    notice("<b>RECORDED OFFLINE EVALUATION. NOT LIVE TRAFFIC PERFORMANCE.</b> The live dashboard has no "
           "ground-truth labels, so it cannot compute live accuracy, precision or recall. Everything on this "
           "tab is a static, recorded result.", "info")

    section("Deployed model: 48-feature Random Forest",
            "Recorded offline Friday holdout results for the model that scores live flows "
            f"(decision threshold {THRESHOLD:.2f} in live use).",
            chip='<span class="chip chip-dep">DEPLOYED · 48 FEATURES · OFFLINE FRIDAY HOLDOUT</span>')
    metric_cards(DEPLOYED_METRICS, "cyan", critical="Recall")
    notice(f"<b>Recall is extremely low (0.0325%).</b> In this recorded holdout the model detected only "
           f"<b>{tp:,}</b> of <b>{attacks:,}</b> attack flows and <b>missed {fn:,} ({fn / attacks:.2%})</b>. "
           "It must not be relied on to detect unseen attack traffic, and this dashboard makes no claim of "
           "reliable detection.", "danger")
    left, right = st.columns([1.5, 1])
    with left, panel():
        show_chart(chart_confusion(), "ch_cm")
    with right:
        st.markdown(f"""
<div class="notice notice-warn" style="margin-top:0">
<b>Reading the matrix</b><br>
Of {total:,} Friday flows, {attacks:,} were attacks. Almost all of them landed in the
<b style="color:#f87171">FN</b> cell (attack predicted as benign).<br><br>
Precision is {tp / (tp + fp):.2%} only because the model flagged very few flows ({tp + fp:,}); about half of
those were correct. Accuracy of 58.92% is close to the {baseline:.2%} obtained by labelling <i>every</i> flow
benign, so it says almost nothing here. ROC-AUC and PR-AUC are threshold-free ranking scores and do not
offset the near-zero recall at the operating threshold.
</div>""", unsafe_allow_html=True)

    st.markdown("---")
    section("Experimental model: 121-feature Random Forest (not deployed)",
            "Reported in the notebook hunter.ipynb. Separate from the deployed model above.",
            chip='<span class="chip chip-exp">EXPERIMENTAL</span>')
    notice("<b>EXPERIMENTAL — OFFLINE — NOTEBOOK-REPORTED — PROVISIONAL.</b> Pending an independent evaluation "
           "audit. These figures do <b>not</b> describe the deployed model and are not merged with its results.",
           "exp")
    st.caption("High-risk tier at probability threshold ≥ 0.08, as reported in the notebook.")
    metric_cards(EXPERIMENTAL_METRICS, "exp")
    a, b = st.columns(2)
    with a:
        st.markdown("""
<div class="notice notice-exp"><b>Still to be independently audited</b><br>
• <b>Train/test independence</b>: no shared or duplicated flows between the splits.<br>
• <b>Threshold selection</b>: how the 0.08 threshold was chosen (it must not be tuned on test data).<br>
• <b>Preprocessing leakage</b>: no scaler, imputer or feature selection fitted using test data.<br><br>
Until then, treat these numbers as unverified. They are also not directly comparable with the recorded Friday
holdout table, because the notebook's evaluation protocol has not been audited.
</div>""", unsafe_allow_html=True)
    with b:
        st.markdown(f"""
<div class="notice notice-warn"><b>Why it is not integrated into live capture</b><br>
The live Scapy flow builder produces <b>{MODEL_FEATURES} features</b>; the experimental model expects
<b>121 features</b>. It is <b>not integrated</b> into live packet capture.<br><br>
Integration requires implementing and validating a compatible feature extractor that reproduces those 121
features as they were computed for training. Padding missing columns or renaming features is not valid: the
model would receive values it never saw in training.
</div>""", unsafe_allow_html=True)

    comparison = pd.DataFrame({
        "": ["Features", "Evidence", "Operating threshold", "Scores live flows", "Status"],
        "Deployed model": [f"{MODEL_FEATURES}", "Recorded offline Friday holdout", f"{THRESHOLD:.2f}",
                           "Yes (via live_ids.py)", "In use"],
        "Experimental model": ["121", "Notebook-reported (hunter.ipynb)", "≥ 0.08 (high-risk tier)",
                               "No: no compatible live feature extractor", "Provisional, unaudited"],
    })
    show_table(comparison)


# ============================================================================
# Packet Inspector and Flow Investigation (reads the persisted packet store;
# never starts or controls capture)
# ============================================================================
PCAP_MIME = "application/vnd.tcpdump.pcap"
PACKET_COLUMNS = ["No.", "Time", "Source IP", "Destination IP", "Src Port", "Dst Port", "Protocol",
                  "Length", "Flags", "Flow", "Verdict", "Info"]


def open_flow_cb(flow_uid: int) -> None:
    """Button callback: runs before the rerun, so it may set widget-bound state."""
    st.session_state["view_mode"] = MODE_FLOW
    st.session_state["fi_flow"] = int(flow_uid)


def open_packet_cb(packet_id: int) -> None:
    st.session_state["view_mode"] = MODE_PACKETS
    st.session_state["pi_selected"] = int(packet_id)
    st.session_state["pi_goto"] = int(packet_id)
    st.session_state["pi_goto_seen"] = int(packet_id)
    st.session_state["pi_follow"] = False


def open_packet_reader():
    """Return (reader, status, error). Never raises; the dashboard keeps working without a store."""
    if PACKET_UI_ERROR:
        return None, None, PACKET_UI_ERROR
    reader = PacketReader(PACKET_DIR)
    if not reader.available():
        return None, None, None
    try:
        return reader, reader.status(), None
    except Exception as exc:  # store being created / corrupted
        return None, None, f"{type(exc).__name__}: {exc}"


def capture_state(ps: dict | None, err: str | None) -> dict:
    if err:
        return {"label": "PACKET STORE ERROR", "tone": "error", "detail": err, "source": ""}
    if ps is None:
        return {"label": "NO PACKET STORE", "tone": "wait", "source": "",
                "detail": "No capture session has written to the packet store yet."}
    source = "PCAP REPLAY" if ps.get("mode") == "replay" else "LIVE CAPTURE"
    age = ps.get("heartbeat_age")
    if ps["alive"]:
        return {"label": "CAPTURING" if source == "LIVE CAPTURE" else "REPLAYING", "tone": "live", "source": source,
                "detail": f"Capture process heartbeat {humanize_age(age)} ago."}
    if ps.get("status") == "stopped":
        return {"label": "CAPTURE STOPPED", "tone": "stale", "source": source,
                "detail": "Clean shutdown. Showing the retained packets of the last session."}
    return {"label": "CAPTURE PROCESS NOT RESPONDING", "tone": "error", "source": source,
            "detail": f"No heartbeat for {humanize_age(age) if age is not None else 'a long time'}; the capture "
                      "process may have crashed. Retained packets are still readable."}


def verdict_text(row: dict) -> str:
    if row.get("flow_uid") is None:
        return "no flow"
    if row.get("flow_label"):
        prob = row.get("flow_prob")
        return f"{row['flow_label']} {prob:.0%}" if prob is not None else row["flow_label"]
    return {"open": "unscored (open)", "unscored": "unscored (no model)",
            "error": "unscored (error)"}.get(row.get("flow_state"), "unscored")


def packet_frame(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=PACKET_COLUMNS)
    df = pd.DataFrame(rows)
    num = lambda col: pd.to_numeric(df[col], errors="coerce").astype("Int64")  # noqa: E731
    return pd.DataFrame({
        "No.": df["id"],
        "Time": [datetime.fromtimestamp(t).strftime("%H:%M:%S.%f")[:-3] for t in df["ts"]],
        "Source IP": df["src_ip"], "Destination IP": df["dst_ip"],
        "Src Port": num("src_port"), "Dst Port": num("dst_port"),
        "Protocol": df["app_proto"].fillna(df["proto"]),
        "Length": num("wirelen"),
        "Flags": [flags_pretty(x) for x in df["tcp_flags"]],
        "Flow": [f"F{int(u)}" if pd.notna(u) else "" for u in df["flow_uid"]],
        "Verdict": [verdict_text(r) for r in rows],
        "Info": df["info"].fillna(""),
    })[PACKET_COLUMNS]


def style_verdict(frame: pd.DataFrame):
    def colour(v):
        v = str(v)
        return ("color:#f87171;font-weight:700" if v.startswith("ATTACK") else
                "color:#4ade80" if v.startswith("BENIGN") else "color:#8fa0b8")
    try:
        styler = frame.style
        return (styler.map if hasattr(styler, "map") else styler.applymap)(colour, subset=["Verdict"])
    except Exception:
        return frame


def packet_table_config() -> dict:
    return {"No.": st.column_config.NumberColumn("No.", format="%d", width="small"),
            "Src Port": st.column_config.NumberColumn("Src Port", format="%d"),
            "Dst Port": st.column_config.NumberColumn("Dst Port", format="%d"),
            "Length": st.column_config.NumberColumn("Length", format="%d"),
            "Info": st.column_config.TextColumn("Info", width="large")}


def selectable_table(name: str, data, ids: list, key: str, height: int, config: dict | None = None) -> None:
    """Row-selectable dataframe. Remembers which ids were rendered so a click can be mapped back to a
    packet/flow id even if rows later shift."""
    st.session_state[f"{name}_key"], st.session_state[f"{name}_ids"] = key, list(ids)
    base = {"hide_index": True, "height": height, "column_config": config}
    variants = [{"width": "stretch", "on_select": "rerun", "selection_mode": "single-row"},
                {"use_container_width": True, "on_select": "rerun", "selection_mode": "single-row"},
                {"use_container_width": True}]       # very old Streamlit: no selection, use "Inspect packet No."
    for extra in variants:
        try:
            st.dataframe(data, key=key, **base, **extra)
            return
        except TypeError:
            continue
        except Exception:
            continue
    st.dataframe(data, hide_index=True)


def poll_selection(name: str):
    """Return a newly clicked row's id (or None). Must run BEFORE the table is re-rendered, because
    the selection indexes refer to the frame the user was looking at (the previous render)."""
    ss = st.session_state
    key = ss.get(f"{name}_key")
    if not key:
        return None
    if ss.get(f"{name}_seen_key") != key:
        ss[f"{name}_seen_key"], ss[f"{name}_seen"] = key, []
    try:
        rows = list(ss[key]["selection"]["rows"]) if key in ss else []
    except Exception:
        rows = []
    seen, ss[f"{name}_seen"] = ss.get(f"{name}_seen", []), rows
    ids = ss.get(f"{name}_ids", [])
    if rows and rows != seen and rows[0] < len(ids):
        return ids[rows[0]]
    return None


def _int_or_none(text: str, label: str):
    text = (text or "").strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        st.warning(f"{label}: '{text}' is not an integer and was ignored.")
        return None


def prepared_download(label: str, key: str, build, filename: str) -> None:
    """Build a (possibly large) PCAP only when asked, then offer it for download."""
    ss = st.session_state
    if st.button(f"Prepare {label}", key=f"{key}_prep"):
        data, written, skipped = build()
        ss[key] = {"data": data, "n": written, "skipped": skipped, "name": filename}
    cache = ss.get(key)
    if cache and cache["name"] == filename:
        st.download_button(f"Download {label} ({cache['n']} packets)", cache["data"], file_name=filename,
                           mime=PCAP_MIME, key=f"{key}_dl", disabled=cache["n"] == 0)
        if cache["skipped"]:
            st.caption(f"{cache['skipped']} packet(s) skipped: raw bytes not retained (metadata-only/headers "
                       "retention, or evicted by the retention limit).")


def render_flow_card(reader, flow: dict, packet_dir_key: str = "") -> None:
    state = flow["state"]
    if flow.get("label"):
        tone = "red" if flow["label"] == "ATTACK" else "green"
        headline = f"{flow['label']}  ·  P(attack) {flow['attack_probability']:.1%}"
        sub = (f"Model prediction at threshold {flow['threshold']:.2f} (scored "
               f"{datetime.fromtimestamp(flow['scored_ts']).strftime('%H:%M:%S')}). A prediction, not proof of compromise.")
    elif state == "open":
        tone, headline = "amber", "NOT CLASSIFIED YET"
        sub = "Flow still active. It is scored by the flow IDS when it completes or expires."
    elif state == "unscored":
        tone, headline = "amber", "NOT SCORED"
        sub = flow.get("note") or "The flow IDS model was unavailable for this flow."
    else:
        tone, headline = "amber", "SCORING ERROR"
        sub = flow.get("note") or "The flow could not be scored."
    st.markdown(f'<div class="kpi kpi-{tone}"><div class="kpi-label">Flow F{flow["flow_uid"]} verdict</div>'
                f'<div class="kpi-value" style="font-size:1.25rem">{escape(headline)}</div>'
                f'<div class="kpi-sub">{escape(sub)}</div></div>', unsafe_allow_html=True)


def render_packet_detail(reader, packet_id: int, prefix: str) -> None:
    row = reader.get_packet(packet_id)
    if not row:
        notice(f"Packet #{packet_id} is not retained (never existed or evicted by the retention limit).", "warn")
        return
    raw = reader.get_raw(packet_id)
    when = datetime.fromtimestamp(row["ts"]).strftime("%Y-%m-%d %H:%M:%S.%f")
    proto = row["app_proto"] or row["proto"] or "?"
    endpoints = (f"{row['src_ip']}{':' + str(row['src_port']) if row['src_port'] is not None else ''} → "
                 f"{row['dst_ip']}{':' + str(row['dst_port']) if row['dst_port'] is not None else ''}"
                 if row["src_ip"] else "no IP addressing")
    section(f"Packet #{packet_id}  ·  {proto}", escape(f"{endpoints}  |  {row['info'] or ''}"))
    if raw:
        retention = ("complete frame" if raw["caplen"] >= raw["origlen"] else
                     f"TRUNCATED by retention policy: {raw['caplen']} of {raw['origlen']} bytes kept")
    else:
        retention = "raw bytes NOT retained (metadata-only retention, or evicted)"
    st.markdown(f'<div class="small">Arrival <b style="color:#e6edf7">{when}</b> (local) · captured length '
                f'<b style="color:#e6edf7">{row["caplen"]}</b> B · wire length <b style="color:#e6edf7">'
                f'{row["wirelen"]}</b> B · link <b style="color:#e6edf7">'
                f'{escape(LINKTYPE_NAMES.get(row["linktype"], str(row["linktype"])))}</b> · {escape(retention)}</div>',
                unsafe_allow_html=True)

    pkt = parse_frame(raw["data"], raw["linktype"]) if raw else None
    left, right = st.columns([1.15, 1])
    with left:
        st.markdown("**Protocol layers**")
        if pkt is None:
            notice("Layer fields cannot be decoded because the raw bytes were not retained. Showing stored "
                   "metadata only.", "warn")
            meta = {k: row[k] for k in ("eth_src", "eth_dst", "ethertype", "ip_ver", "src_ip", "dst_ip", "ttl",
                                        "src_port", "dst_port", "proto", "app_proto", "tcp_flags") if row[k] is not None}
            show_table(pd.DataFrame({"Field": list(meta), "Value": [str(v) for v in meta.values()]}))
        else:
            tree = layers_tree(pkt)
            with st.expander("Frame", expanded=False):
                show_table(pd.DataFrame({"Field": ["number", "arrival time", "captured length", "wire length",
                                                   "link type", "layers"],
                                         "Value": [str(packet_id), when, f"{raw['caplen']} bytes", f"{raw['origlen']} bytes",
                                                   str(LINKTYPE_NAMES.get(raw["linktype"], raw["linktype"])),
                                                   " > ".join(layer["class"] for layer in tree)]}))
            for i, layer in enumerate(tree):
                fields = list(layer["fields"])
                if layer["class"] == "TCP":
                    letters = "".join(c for c in dict(fields).get("flags", "") if c in "FSRPAUEC")
                    fields.append(("flags (decoded)", flags_pretty(letters) or "none"))
                with st.expander(f"{layer['name']}  ·  {layer['summary']}"[:140], expanded=i < 3):
                    show_table(pd.DataFrame(fields, columns=["Field", "Value"]))
            if row["app_proto"] == "TLS":
                notice("TLS records are encrypted. Only record/handshake metadata is shown; application data "
                       "is <b>not</b> decrypted.", "info")
    with right:
        t_hex, t_flow, t_exp = st.tabs(["Hex / ASCII", "Flow", "Export"])
        with t_hex:
            if pkt is None:
                empty_state("No raw bytes retained for this packet.")
            else:
                c1, c2 = st.columns(2)
                region = c1.selectbox("Region", ["Entire frame", "Transport payload"], key=f"{prefix}_hexregion")
                limit = c2.select_slider("Preview length (bytes)", [64, 128, 256, 512, 1024, 2048, 4096, 16384],
                                         value=512, key=f"{prefix}_hexlen")
                data = raw["data"] if region == "Entire frame" else transport_payload(pkt)
                if not data:
                    empty_state("This packet has no transport payload." if region != "Entire frame" else "Empty frame.")
                else:
                    st.code(format_hexdump(data, limit), language=None)
                    st.caption(f"Offsets are relative to the start of the {'frame' if region == 'Entire frame' else 'payload'}. "
                               f"{len(data):,} byte(s) available"
                               + (f"; preview truncated to {limit:,}." if len(data) > limit else "."))
        with t_flow:
            if row["flow_uid"] is None:
                empty_state("This packet is not part of a tracked flow. The flow builder only tracks TCP/UDP over "
                            "IP; ICMP, ARP and other packets are inspected but not flow-scored.")
            else:
                flow = reader.get_flow(row["flow_uid"])
                if not flow:
                    empty_state("The flow record was evicted by the retention limit.")
                else:
                    render_flow_card(reader, flow)
                    dur = max(0.0, (flow["last_ts"] - flow["first_ts"]) * 1e6)
                    total = flow["fwd_packets"] + flow["bwd_packets"]
                    direction = {"fwd": "initiator → responder (forward)", "bwd": "responder → initiator (backward)"}.get(
                        row["direction"], "unknown")
                    show_table(pd.DataFrame({"Field": [
                        "Flow instance", "Endpoints (initiator → responder)", "Protocol", "Started", "Last packet",
                        "Duration", "Packets in flow", "Retained packets", "This packet's direction"], "Value": [
                        f"F{flow['flow_uid']} (instance {flow['generation']} of this 5-tuple)",
                        f"{flow['src_ip']}:{flow['src_port']} → {flow['dst_ip']}:{flow['dst_port']}", flow["proto"],
                        datetime.fromtimestamp(flow["first_ts"]).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                        datetime.fromtimestamp(flow["last_ts"]).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                        format_duration(dur) + ("" if flow["state"] != "open" else " (so far)"),
                        f"{total} ({flow['fwd_packets']} fwd / {flow['bwd_packets']} bwd)",
                        str(flow["retained_packets"]), direction]}))
                    st.button("Open this flow in Flow Investigation", key=f"{prefix}_openflow",
                              on_click=open_flow_cb, args=(flow["flow_uid"],))
        with t_exp:
            data, written, _ = reader.export_pcap([packet_id])
            if written:
                st.download_button("Download this packet (.pcap)", data, file_name=f"packet_{packet_id}.pcap",
                                   mime=PCAP_MIME, key=f"{prefix}_dl_pkt")
            else:
                st.caption("PCAP export unavailable: raw bytes were not retained for this packet.")
            sid = reader.status().get("session_id", "s")
            if row["flow_uid"] is not None:
                uid = row["flow_uid"]
                prepared_download(f"flow F{uid} packets", f"{prefix}_exp_flow",
                                  lambda: reader.export_pcap([p["id"] for p in reader.flow_packets(uid)]),
                                  f"flow_F{uid}_{sid}.pcap")
            prepared_download("all retained packets", f"{prefix}_exp_all",
                              lambda: reader.export_pcap(reader.all_packet_ids()), f"all_retained_{sid}.pcap")
            st.caption("Exports copy the stored capture records byte-for-byte; nothing is regenerated.")


def render_packet_header(mode: str, cs: dict, ps: dict | None) -> None:
    sub = ("Wireshark-style view of individual packets seen by the single Scapy capture stream. "
           "No ML is used here." if mode == MODE_PACKETS else
           "All retained packets of one flow instance, with the flow IDS verdict once it is available.")
    chips = f'<span class="pill pill-mode">{escape(mode.upper())}</span><span class="pill pill-{cs["tone"]}">{cs["label"]}</span>'
    if cs["source"]:
        chips += f'<span class="pill pill-mode">{cs["source"]}</span>'
    model = (ps or {}).get("model_status")
    model_txt = ("" if not model else f'<span>Flow IDS model: <b>{escape(model.split(":")[0])}</b></span>')
    st.markdown(f"""
<div class="hdr"><div class="hdr-title">AI-NIDS &nbsp;/&nbsp; {escape(mode)}<small>{sub}</small></div>
<div class="hdr-meta">{chips}{model_txt}<span>Store: <b>{escape(str(PACKET_DIR))}</b></span></div></div>""",
                unsafe_allow_html=True)
    if cs["detail"]:
        st.caption(cs["detail"])
    if model and model.startswith("unavailable"):
        notice("<b>Flow IDS model unavailable.</b> Packets and flows are still recorded and inspectable; flows "
               "are not scored.", "warn")
    if ps and ps.get("mode") == "replay":
        notice("<b>PCAP replay.</b> These packets come from a replayed capture file, not from live traffic.", "info")


def render_packet_kpis(reader, ps: dict) -> None:
    counts = reader.flow_state_counts()
    ret = json.loads(ps.get("retention", "{}") or "{}") if ps.get("retention") else {}
    seen = int(float(ps.get("packets_seen", 0) or 0))
    dropped = int(float(ps.get("packets_dropped", 0) or 0))
    cards = [
        ("Packets retained", f"{ps['retained_packets']:,}", f"limit {ret.get('max_packets', '?'):,}" if ret else "", "cyan"),
        ("Packets seen", f"{seen:,}", "since this capture session started", "cyan"),
        ("Dropped", f"{dropped:,}", "queue full; counted, never silent", "red" if dropped else "green"),
        ("Retention", str(ret.get("payload_mode", "?")).upper(), "raw-byte policy", "amber"),
        ("Flows retained", f"{ps['retained_flows']:,}", f"{counts.get('open', 0)} open · {counts.get('unscored', 0)} unscored", "cyan"),
        ("Suspicious flows", f"{counts.get('ATTACK', 0):,}", "flow IDS predicted ATTACK (not confirmed)", "red"),
    ]
    for slot, (label, value, sub, tone) in zip(st.columns(6), cards):
        slot.markdown(f'<div class="kpi kpi-{tone}" style="min-height:92px"><div class="kpi-label">{label}</div>'
                      f'<div class="kpi-value" style="font-size:1.5rem">{value}</div><div class="kpi-sub">{sub}</div></div>',
                      unsafe_allow_html=True)


def chart_packet_protocols(reader):
    rows = reader.protocol_counts()
    if not rows:
        return None
    df = pd.DataFrame(rows).iloc[::-1]
    fig = go.Figure(go.Bar(y=df["protocol"], x=df["packets"], orientation="h", marker_color=CYAN,
                           text=[f"{v:,}" for v in df["packets"]], textposition="outside", cliponaxis=False))
    fig.update_xaxes(range=[0, df["packets"].max() * 1.2])
    return style_fig(fig, "Protocol distribution (retained packets)", False, height=260)


def render_suspicious_flows(reader) -> None:
    flows = reader.recent_flows(8, suspicious_only=True)
    if not flows:
        empty_state("No flow has been classified as ATTACK in this session. That is not proof of safety: the "
                    "deployed model's recorded offline recall is very low.")
        return
    show_table(pd.DataFrame({
        "Flow": [f"F{f['flow_uid']}" for f in flows],
        "Endpoints": [f"{f['src_ip']}:{f['src_port']} → {f['dst_ip']}:{f['dst_port']}" for f in flows],
        "Proto": [f["proto"] for f in flows],
        "P(attack)": [f["attack_probability"] * 100 for f in flows],
        "Packets": [f["retained_packets"] for f in flows],
        "Last packet": [datetime.fromtimestamp(f["last_ts"]).strftime("%H:%M:%S") for f in flows]}),
        config={"P(attack)": st.column_config.ProgressColumn("P(attack)", min_value=0, max_value=100, format="%.0f%%")})
    pick = st.selectbox("Open a suspicious flow", [f["flow_uid"] for f in flows], key="pi_susp_pick",
                        format_func=lambda u: f"F{u}")
    st.button("Open in Flow Investigation", key="pi_susp_open", on_click=open_flow_cb, args=(pick,))


def page_packets(reader, ps: dict) -> None:
    ss = st.session_state
    # 1. selection made by clicking a table row (must be handled before widgets are created)
    picked = poll_selection("pi")
    ss.setdefault("pi_follow", True)
    ss.setdefault("pi_gen", 0)
    ss.setdefault("pi_goto", max(1, reader.max_id()))
    ss.setdefault("pi_goto_seen", ss["pi_goto"])
    if picked is not None:
        ss["pi_selected"], ss["pi_goto"], ss["pi_goto_seen"] = picked, picked, picked
        ss["pi_follow"] = False            # freeze the table so the row indexes stay valid
    # 2. top control row (goto comes before the follow toggle so it may pause it)
    render_packet_kpis(reader, ps)
    c1, c2, c3 = st.columns([1, 1.2, 3])
    goto = c1.number_input("Inspect packet No.", min_value=1, step=1, key="pi_goto")
    if goto != ss["pi_goto_seen"]:
        ss["pi_selected"], ss["pi_goto_seen"], ss["pi_follow"] = int(goto), goto, False
    was_following = ss.get("_pi_was_following", True)
    follow = c2.toggle("Follow live capture", key="pi_follow",
                       help="Off freezes the table at a snapshot so you can inspect packets without rows shifting.")
    if follow and not was_following:
        ss["pi_gen"] += 1                  # new table identity: clears stale row selection
        ss.pop("pi_snapshot_frozen", None)
    ss["_pi_was_following"] = follow
    if follow and st_autorefresh is not None:
        st_autorefresh(interval=REFRESH_MS, key="pkt_refresh")

    # 3. filters
    with st.expander("Display filter and search", expanded=True):
        expr = st.text_input("Display filter", key="pi_expr", placeholder="e.g.  tcp.port == 443 and ip.src == 192.168.1.10")
        with st.expander("Supported filter syntax (a documented subset, not full Wireshark)"):
            st.markdown(FILTER_HELP)
        protos = [r["protocol"] for r in reader.protocol_counts()]
        if "pi_protos" in ss:
            ss["pi_protos"] = [p for p in ss["pi_protos"] if p in protos]
        r1 = st.columns(5)
        src_ip = r1[0].text_input("Source IP contains", key="pi_srcip")
        dst_ip = r1[1].text_input("Destination IP contains", key="pi_dstip")
        src_port = r1[2].text_input("Source port", key="pi_sport")
        dst_port = r1[3].text_input("Destination port", key="pi_dport")
        flow_id = r1[4].text_input("Flow ID (number)", key="pi_flowid")
        r2 = st.columns([1.4, 1.4, 0.8, 0.8, 1.2, 0.8])
        protocols = r2[0].multiselect("Protocol", protos, key="pi_protos", placeholder="All protocols")
        flags = r2[1].multiselect("TCP flags (all must be set)", ["SYN", "ACK", "FIN", "RST", "PSH", "URG"], key="pi_flags")
        min_len = r2[2].text_input("Min length", key="pi_minlen")
        max_len = r2[3].text_input("Max length", key="pi_maxlen")
        verdict = r2[4].selectbox("Flow association", ["any", "suspicious", "benign", "unscored", "noflow"], key="pi_verdict",
                                  format_func={"any": "Any", "suspicious": "Suspicious (ATTACK)", "benign": "Benign",
                                               "unscored": "Unscored flow", "noflow": "No flow"}.get)
        limit = r2[5].selectbox("Rows", [100, 250, 500, 1000], key="pi_limit")

    snap = reader.max_id() if follow else ss.get("pi_snapshot", reader.max_id())
    if follow:
        ss["pi_snapshot"] = snap
    try:
        where, params = build_where(
            expr, src_ip=src_ip, dst_ip=dst_ip, src_port=_int_or_none(src_port, "Source port"),
            dst_port=_int_or_none(dst_port, "Destination port"), protocols=protocols,
            flags_all=[f.lower() for f in flags], min_len=_int_or_none(min_len, "Min length"),
            max_len=_int_or_none(max_len, "Max length"), flow_uid=_int_or_none(flow_id, "Flow ID"),
            verdict=verdict, max_id=snap)
        rows = reader.query_packets(where, params, limit=limit, newest_first=True)
        matching = reader.count_matching(where, params)
    except FilterError as exc:
        st.error(f"Filter error: {exc}")
        rows, matching = [], 0
    c3.markdown(f'<div class="small" style="padding-top:1.9rem">Showing <b style="color:#e6edf7">{len(rows):,}</b> of '
                f'<b style="color:#e6edf7">{matching:,}</b> matching packets · '
                + ("following live capture" if follow else f"<b style='color:#fbbf24'>PAUSED at packet #{snap}</b> "
                   "(switch 'Follow live capture' on to resume)") + "</div>", unsafe_allow_html=True)

    # 4. packet table
    if rows:
        sig = abs(hash((expr, src_ip, dst_ip, src_port, dst_port, flow_id, tuple(protocols), tuple(flags), min_len,
                        max_len, verdict, limit)))
        frame = packet_frame(rows)
        selectable_table("pi", style_verdict(frame), [r["id"] for r in rows], f"pi_tbl_{sig}_{ss['pi_gen']}", 380,
                         packet_table_config())
    elif matching == 0 and ps["retained_packets"] == 0:
        empty_state("The packet store is empty: the capture has not recorded any packets yet.")
    else:
        empty_state("No packets match the current filters.")

    # 5. detail panel
    st.markdown("---")
    selected = ss.get("pi_selected")
    if selected is None:
        empty_state("Select a packet in the table (click a row), or type a number in <b>Inspect packet No.</b>, "
                    "to see its decoded layers, hex/ASCII payload and flow.")
    else:
        render_packet_detail(reader, int(selected), "pi")

    # 6. analytics strip
    st.markdown("---")
    a, b = st.columns([1, 1.3])
    with a, panel():
        chart_or_empty(chart_packet_protocols(reader), "ch_pktproto", "No packets yet.")
    with b, panel():
        section("Recent suspicious-flow associations", "Flows the flow IDS predicted as ATTACK; open one to "
                "inspect its exact packets.")
        render_suspicious_flows(reader)


def _flow_label(f: dict) -> str:
    verdict = (f"{f['label']} {f['attack_probability']:.0%}" if f.get("label") else
               {"open": "open", "unscored": "unscored", "error": "error"}.get(f["state"], f["state"]))
    return (f"F{f['flow_uid']} · {f['proto']} {f['src_ip']}:{f['src_port']} → {f['dst_ip']}:{f['dst_port']} · {verdict}"
            f" · {f['retained_packets']} pkts")


def chart_flow_timeline(pkts: list[dict]):
    df = pd.DataFrame(pkts)
    if df.empty:
        return None
    t0 = df["ts"].min()
    fig = go.Figure()
    for direction, colour, name in (("fwd", CYAN, "initiator → responder"), ("bwd", AMBER, "responder → initiator")):
        d = df[df["direction"] == direction]
        if len(d):
            fig.add_trace(go.Scatter(x=(d["ts"] - t0), y=d["wirelen"], mode="markers", name=name, marker=dict(color=colour, size=9),
                                     customdata=d["id"], hovertemplate="packet #%{customdata}<br>%{x:.4f} s, %{y} B<extra></extra>"))
    fig.update_xaxes(title_text="Seconds since first retained packet"); fig.update_yaxes(title_text="Packet length (B)")
    return style_fig(fig, "Packets in this flow over time", False, height=260)


def page_flow(reader, ps: dict, use_ws: bool = False) -> None:
    ss = st.session_state
    picked = poll_selection("fi")
    render_packet_kpis(reader, ps)
    only_susp = st.checkbox("Only suspicious flows (predicted ATTACK)", key="fi_susp")
    flows = reader.recent_flows(200, suspicious_only=only_susp)
    by_uid = {f["flow_uid"]: f for f in flows}
    options = list(by_uid)
    want = ss.get("fi_flow")
    if want is not None and want not in by_uid:
        extra = reader.get_flow(want)
        if extra:
            by_uid[want] = extra; options.insert(0, want)
        else:
            ss.pop("fi_flow", None)
    if not options:
        empty_state("No flows recorded yet." if not only_susp else "No flow has been classified as ATTACK in this session.")
        return
    uid = st.selectbox("Flow instance", options, key="fi_flow", format_func=lambda u: _flow_label(by_uid[u]))
    flow = reader.get_flow(uid)
    if not flow:
        empty_state("This flow is no longer retained.")
        return
    if flow["state"] == "open" and ps["alive"] and st_autorefresh is not None:
        st_autorefresh(interval=REFRESH_MS, key="flow_refresh")
    if ss.get("fi_sel_flow") != uid:
        ss["fi_sel_flow"], ss["fi_selected"] = uid, None

    pkts = reader.flow_packets(uid)
    total = flow["fwd_packets"] + flow["bwd_packets"]
    dur = max(0.0, (flow["last_ts"] - flow["first_ts"]) * 1e6)
    section(f"Flow F{uid}", f"Instance {flow['generation']} of this 5-tuple. Packets are linked by flow-instance ID, "
            "so a later flow reusing the same addresses/ports after a timeout is a different instance.")
    cards = st.columns([1.6, 1.2, 1.2, 1.4])
    cards[0].markdown(f'<div class="kpi kpi-cyan"><div class="kpi-label">Endpoints (initiator → responder)</div>'
                      f'<div class="kpi-value" style="font-size:1.05rem">{escape(flow["src_ip"])}:{flow["src_port"]}<br>'
                      f'→ {escape(flow["dst_ip"])}:{flow["dst_port"]}</div>'
                      f'<div class="kpi-sub">{escape(flow["proto"])}</div></div>', unsafe_allow_html=True)
    cards[1].markdown(f'<div class="kpi kpi-cyan"><div class="kpi-label">Timing</div>'
                      f'<div class="kpi-value" style="font-size:1.05rem">{format_duration(dur)}{" so far" if flow["state"] == "open" else ""}</div>'
                      f'<div class="kpi-sub">{datetime.fromtimestamp(flow["first_ts"]).strftime("%H:%M:%S.%f")[:-3]} → '
                      f'{datetime.fromtimestamp(flow["last_ts"]).strftime("%H:%M:%S.%f")[:-3]}</div></div>', unsafe_allow_html=True)
    cards[2].markdown(f'<div class="kpi kpi-cyan"><div class="kpi-label">Packets</div>'
                      f'<div class="kpi-value" style="font-size:1.05rem">{total} in flow</div>'
                      f'<div class="kpi-sub">{flow["fwd_packets"]} fwd / {flow["bwd_packets"]} bwd · '
                      f'{flow["retained_packets"]} retained</div></div>', unsafe_allow_html=True)
    with cards[3]:
        render_flow_card(reader, flow)
    if flow["retained_packets"] < total:
        notice(f"Only {flow['retained_packets']} of {total} packets of this flow are retained (retention limit, "
               "queue drops, or metadata policy). The list below shows retained packets only.", "warn")
    others = [f for f in reader.same_tuple_flows(flow["flow_key"]) if f["flow_uid"] != uid]
    if others:
        st.caption("Other instances of this 5-tuple: " + ", ".join(
            f"F{f['flow_uid']} (instance {f['generation']}, {f['label'] or f['state']})" for f in others))

    if not pkts:
        empty_state("No packets of this flow are retained.")
        return
    if use_ws:
        _flow_ws_section(reader, ps, uid, pkts, flow)
        return
    left, right = st.columns([1.7, 1])
    with left:
        frame = packet_frame(pkts)
        frame.insert(8, "Dir", ["→" if p["direction"] == "fwd" else "←" for p in pkts])
        selectable_table("fi", style_verdict(frame), [p["id"] for p in pkts], f"fi_tbl_{uid}", 330, packet_table_config())
    with right, panel():
        chart_or_empty(chart_flow_timeline(pkts), f"ch_flowtl_{uid}", "No packets.")
    if picked is not None:
        ss["fi_selected"] = picked
    sid = ps.get("session_id", "s")
    prepared_download(f"flow F{uid} packets", "fi_exp_flow", lambda: reader.export_pcap([p["id"] for p in pkts]),
                      f"flow_F{uid}_{sid}.pcap")
    st.markdown("---")
    sel = ss.get("fi_selected")
    if sel is None:
        empty_state("Select a packet of this flow to inspect its layers and payload.")
    else:
        st.button("Open in Packet Inspector", key="fi_open_pkt", on_click=open_packet_cb, args=(sel,))
        render_packet_detail(reader, int(sel), "fi")


# ============================================================================
# TShark-backed Wireshark-style Packet Inspector
# (dissection is done by the separate worker; this page only reads its results)
# ============================================================================
@st.cache_data(ttl=20, show_spinner=False)
def tshark_status() -> dict:
    """Executable check (cached 20 s so reruns do not spawn processes)."""
    if TSHARK_UI_ERROR:
        return {"ok": False, "message": TSHARK_UI_ERROR, "path": "", "version": ""}
    try:
        info = find_tshark()
        return {"ok": True, "path": info.path, "version": info.version, "message": ""}
    except TSharkUnavailable as exc:
        return {"ok": False, "message": str(exc), "path": "", "version": ""}


def render_quick_filters(reader, prefix: str) -> dict:
    """Structured filters on capture-time metadata (kept from the Scapy inspector)."""
    protos = [r["protocol"] for r in reader.protocol_counts()]
    if f"{prefix}_protos" in st.session_state:
        st.session_state[f"{prefix}_protos"] = [p for p in st.session_state[f"{prefix}_protos"] if p in protos]
    r1 = st.columns(5)
    src_ip = r1[0].text_input("Source IP contains", key=f"{prefix}_srcip")
    dst_ip = r1[1].text_input("Destination IP contains", key=f"{prefix}_dstip")
    src_port = r1[2].text_input("Source port", key=f"{prefix}_sport")
    dst_port = r1[3].text_input("Destination port", key=f"{prefix}_dport")
    flow_id = r1[4].text_input("Flow ID (number)", key=f"{prefix}_flowid")
    r2 = st.columns([1.4, 1.4, 0.8, 0.8, 1.2])
    protocols = r2[0].multiselect("Protocol (capture-time)", protos, key=f"{prefix}_protos", placeholder="All")
    flags = r2[1].multiselect("TCP flags (all set)", ["SYN", "ACK", "FIN", "RST", "PSH", "URG"], key=f"{prefix}_flags")
    min_len = r2[2].text_input("Min length", key=f"{prefix}_minlen")
    max_len = r2[3].text_input("Max length", key=f"{prefix}_maxlen")
    verdict = r2[4].selectbox("Flow association", ["any", "suspicious", "benign", "unscored", "noflow"], key=f"{prefix}_verdict",
                              format_func={"any": "Any", "suspicious": "Suspicious (ATTACK)", "benign": "Benign",
                                           "unscored": "Unscored flow", "noflow": "No flow"}.get)
    return dict(src_ip=src_ip, dst_ip=dst_ip, src_port=_int_or_none(src_port, "Source port"),
                dst_port=_int_or_none(dst_port, "Destination port"), protocols=protocols,
                flags_all=[f.lower() for f in flags], min_len=_int_or_none(min_len, "Min length"),
                max_len=_int_or_none(max_len, "Max length"), flow_uid=_int_or_none(flow_id, "Flow ID"), verdict=verdict)


def rows_without_dissection(reader, where: str, params, limit: int) -> list[dict]:
    """Packet rows straight from the capture-time metadata (used before the worker has produced anything)."""
    out = []
    for r in reader.query_packets(where, params, limit=limit, newest_first=True)[::-1]:
        r = dict(r)
        r["scapy_info"] = r.pop("info", "")
        out.append(r)
    return out


def ws_panel(reader, dreader, where: str, params, prefix: str, *, limit: int, follow: bool, expr_hash=None,
             status_text: str = "", height: int = 720, show_hidden: bool = False, key_suffix: str = ""):
    """Render the three-pane view; returns the selected packet id. Selection is by packet id (not row index),
    so it survives new packets arriving."""
    ss = st.session_state
    key = f"{prefix}_ws{key_suffix}"
    val = ss.get(key)
    if isinstance(val, dict) and val.get("nonce") != ss.get(f"{key}_nonce"):
        ss[f"{key}_nonce"], ss[f"{prefix}_selected"] = val.get("nonce"), val.get("selected")
    sel = ss.get(f"{prefix}_selected")
    if dreader.available():
        rows_db = dreader.list_rows(where, params, limit=limit, expr_hash=expr_hash)
    else:
        rows_db = rows_without_dissection(reader, where, params, limit)
    sid = reader.status().get("session_id", "s")
    t0 = ss.setdefault(f"ws_t0_{sid}", reader.first_ts() or 0.0)
    detail = build_detail(reader, dreader if dreader.available() else None, int(sel)) if sel else None
    wireshark_view(build_rows(rows_db, t0), detail, sel, follow, status_text, height=height, show_hidden=show_hidden, key=key)
    return sel


def _ctx_flow(reader, row: dict, prefix: str) -> None:
    if row["flow_uid"] is None:
        empty_state("This packet is not part of a tracked flow. The flow builder only tracks TCP/UDP over IP; "
                    "ICMP, ARP and other packets are inspected but not flow-scored.")
        return
    flow = reader.get_flow(row["flow_uid"])
    if not flow:
        empty_state("The flow record was evicted by the retention limit.")
        return
    render_flow_card(reader, flow)
    dur = max(0.0, (flow["last_ts"] - flow["first_ts"]) * 1e6)
    total = flow["fwd_packets"] + flow["bwd_packets"]
    direction = {"fwd": "initiator → responder (forward)", "bwd": "responder → initiator (backward)"}.get(row["direction"], "unknown")
    show_table(pd.DataFrame({"Field": [
        "Flow instance", "Endpoints (initiator → responder)", "Protocol", "Started", "Last packet", "Duration",
        "Packets in flow", "Retained packets", "This packet's direction"], "Value": [
        f"F{flow['flow_uid']} (instance {flow['generation']} of this 5-tuple)",
        f"{flow['src_ip']}:{flow['src_port']} → {flow['dst_ip']}:{flow['dst_port']}", flow["proto"],
        datetime.fromtimestamp(flow["first_ts"]).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
        datetime.fromtimestamp(flow["last_ts"]).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
        format_duration(dur) + ("" if flow["state"] != "open" else " (so far)"),
        f"{total} ({flow['fwd_packets']} fwd / {flow['bwd_packets']} bwd)", str(flow["retained_packets"]), direction]}))
    st.button("Open this flow in Flow Investigation", key=f"{prefix}_ctx_openflow", on_click=open_flow_cb, args=(flow["flow_uid"],))


def _ctx_export(reader, row: dict, packet_id: int, prefix: str) -> None:
    data, written, _ = reader.export_pcap([packet_id])
    if written:
        st.download_button("Download this packet (.pcap)", data, file_name=f"packet_{packet_id}.pcap", mime=PCAP_MIME,
                           key=f"{prefix}_ctx_dl_pkt")
    else:
        st.caption("PCAP export unavailable: raw bytes were not retained for this packet.")
    sid = reader.status().get("session_id", "s")
    if row["flow_uid"] is not None:
        uid = row["flow_uid"]
        prepared_download(f"flow F{uid} packets", f"{prefix}_ctx_exp_flow",
                          lambda: reader.export_pcap([p["id"] for p in reader.flow_packets(uid)]), f"flow_F{uid}_{sid}.pcap")
    prepared_download("all retained packets", f"{prefix}_ctx_exp_all",
                      lambda: reader.export_pcap(reader.all_packet_ids()), f"all_retained_{sid}.pcap")
    st.caption("Exports copy the stored capture records byte-for-byte; TShark output never replaces the capture.")


def render_packet_context(reader, packet_id: int, prefix: str) -> None:
    """Flow association + export for the packet selected in the Wireshark view."""
    row = reader.get_packet(packet_id)
    if not row:
        notice(f"Packet #{packet_id} is no longer retained (evicted by the retention limit).", "warn")
        return
    section(f"Packet #{packet_id}: flow association and export",
            "The decoded layers and bytes are in the Wireshark view above; this panel adds the AI-NIDS flow context.")
    c1, c2 = st.columns([1.5, 1])
    with c1:
        _ctx_flow(reader, row, prefix)
    with c2:
        _ctx_export(reader, row, packet_id, prefix)


def render_tshark_banners(ts: dict, dm: dict, cov: dict | None) -> None:
    if not ts["ok"]:
        notice("<b>TShark is not available.</b> The packet list and hex view below come from the Scapy capture "
               "metadata only; Wireshark-engine dissection needs TShark.<br><br>"
               + escape(ts["message"]).replace("\n", "<br>"), "warn")
        return
    state = dm.get("state")
    if not dm:
        notice("<b>TShark found</b> (" + escape(ts["version"]) + ") <b>but the dissection worker has not run yet.</b> "
               "Start it with <code>python tshark_worker.py --packet-dir live_ids/packets</code> (or capture with "
               "<code>live_ids.py --dissect</code>). Until then rows show Scapy summaries in italics.", "info")
    elif state == "unavailable":
        notice("<b>The dissection worker could not find TShark.</b> " + escape(dm.get("message", "")), "warn")
    elif not dm.get("alive") and state not in ("stopped",):
        notice("<b>Dissection worker not responding.</b> Dissected packets remain readable; new packets will not be "
               "dissected until it is restarted.", "warn")
    if cov and cov["retained_with_bytes"] and cov["dissected"] < cov["retained_with_bytes"] and dm.get("alive"):
        st.caption(f"TShark has dissected {cov['dissected']:,} of {cov['retained_with_bytes']:,} retained packets "
                   "(the rest are queued; this is a short delay, not an error).")


def page_packets_ws(reader, ps: dict, ts: dict) -> None:
    ss = st.session_state
    dreader = DissectionReader(PACKET_DIR)
    dm = dreader.meta() if dreader.available() else {}
    cov = dreader.coverage() if dreader.available() else None
    render_packet_kpis(reader, ps)
    render_tshark_banners(ts, dm, cov)
    ss.setdefault("pi_follow", True)
    c1, c2, c3, c4 = st.columns([1.1, 1.3, 0.9, 4])
    follow = c1.toggle("Follow live capture", key="pi_follow")
    show_hidden = c2.toggle("Show hidden fields", key="pi_hidden", help="Fields Wireshark marks as hidden.")
    limit = c3.selectbox("Rows", [250, 500, 1000, 2000], index=2, key="pi_wslimit")
    expr = c4.text_input("TShark display filter", key="pi_dfilter", placeholder="tcp.port == 443 and ip.addr == 192.168.1.10   (Wireshark display-filter syntax, evaluated by TShark)")
    with st.expander("Quick filters on capture-time metadata (IP, port, protocol, TCP flags, length, flow, verdict)"):
        qf = render_quick_filters(reader, "pq")
    expr_hash, filter_note, busy = None, "", False
    if expr.strip():
        if not ts["ok"]:
            st.warning("TShark display filters need TShark. Use the quick filters, or install TShark.")
        else:
            try:
                expr = check_filter_text(expr)
                rec = dreader.request_filter(expr) if dreader.available() else None
                if rec is None:
                    st.caption("The filter will be evaluated by TShark once the dissection worker is running.")
                elif rec["status"] == "invalid":
                    st.error(f"Invalid display filter (checked by TShark): {rec['message']}")
                elif rec["status"] in ("error", "expired"):
                    st.warning("The filter evaluation stopped; it will restart automatically.")
                elif rec["status"] == "pending":
                    st.caption("Validating the filter with TShark…")
                    busy = True
                else:
                    expr_hash = rec["expr_hash"]
                    if not rec["caught_up"]:
                        st.caption(f"TShark is replaying the retained packets through this filter (up to packet #{rec['cursor']}); results are partial.")
                        busy = True
                    filter_note = f" · display filter: {expr}"
            except ValueError as exc:
                st.error(f"Filter rejected: {exc}")
    try:
        where, params = build_where("", **qf)
    except FilterError as exc:
        st.error(f"Filter error: {exc}")
        where, params = "1=0", []
    if (follow or busy) and st_autorefresh is not None:
        st_autorefresh(interval=REFRESH_MS, key="pkt_refresh")
    state = (dm.get("tshark_version") and f"TShark {dm['tshark_version']}") or (ts["ok"] and f"TShark {ts['version']}") or "TShark unavailable"
    cov_txt = f" · {cov['dissected']:,}/{cov['retained_with_bytes']:,} dissected" if cov else ""
    status = f"{state}{cov_txt}{filter_note} · selection by packet id is kept while new packets arrive"
    sel = ws_panel(reader, dreader, where, params, "pi", limit=limit, follow=follow, expr_hash=expr_hash,
                   status_text=status, show_hidden=show_hidden)
    st.markdown("---")
    if sel is None:
        empty_state("Click a packet in the list (or use the arrow keys) to see its TShark protocol tree and bytes; "
                    "click a field to highlight its bytes.")
    else:
        render_packet_context(reader, int(sel), "pi")
    st.markdown("---")
    a, b = st.columns([1, 1.3])
    with a, panel():
        chart_or_empty(chart_packet_protocols(reader), "ch_pktproto", "No packets yet.")
    with b, panel():
        section("Recent suspicious-flow associations", "Flows the flow IDS predicted as ATTACK; open one to "
                "inspect its exact packets.")
        render_suspicious_flows(reader)


def _flow_ws_section(reader, ps: dict, uid: int, pkts: list, flow: dict) -> None:
    """Flow Investigation: the same Wireshark view restricted to this exact flow instance."""
    dreader = DissectionReader(PACKET_DIR)
    with st.expander("Packet length timeline", expanded=False):
        chart_or_empty(chart_flow_timeline(pkts), f"ch_flowtl_{uid}", "No packets.")
    sid = ps.get("session_id", "s")
    prepared_download(f"flow F{uid} packets", "fi_exp_flow", lambda: reader.export_pcap([p["id"] for p in pkts]),
                      f"flow_F{uid}_{sid}.pcap")
    status = f"Flow F{uid} · {len(pkts)} retained packets · only packets of this flow instance are listed"
    sel = ws_panel(reader, dreader, "p.flow_uid = ?", [uid], "fi", limit=2000, follow=flow["state"] == "open",
                   status_text=status, height=660, key_suffix=f"_{uid}")
    st.markdown("---")
    if sel is None:
        empty_state("Click a packet of this flow to see its TShark protocol tree and bytes.")
    else:
        st.button("Open in Packet Inspector", key="fi_open_pkt", on_click=open_packet_cb, args=(sel,))
        render_packet_context(reader, int(sel), "fi")


def render_packet_page(mode: str, now: float) -> None:
    reader, ps, err = open_packet_reader()
    cs = capture_state(ps, err)
    ts = tshark_status()
    try:
        dm = DissectionReader(PACKET_DIR).meta() if not TSHARK_UI_ERROR and DissectionReader(PACKET_DIR).available() else {}
    except Exception:
        dm = {}
    render_sidebar(None, None, False, now, pstat=ps, cstate=cs, tstat=(ts, dm))
    render_packet_header(mode, cs, ps)
    if err and reader is None:
        notice(f"<b>Packet inspector unavailable.</b> {escape(err)}<br>Install the dependencies "
               "(<code>pip install -r requirements.txt</code>). The rest of the dashboard is unaffected.", "danger")
        return
    if reader is None or ps is None:
        empty_state("<b>No packets captured yet.</b><br>Start the capture process in a separate terminal "
                    "(see RUN.md), for example:<br><code>sudo .venv/bin/python live_ids.py --live --iface en0 "
                    "--csv live_ids/live_predictions.csv --packet-dir live_ids/packets --dissect</code><br>This dashboard "
                    "only reads the store; it never starts or stops capture and never invents packets.")
        return
    use_ws = bool(ts["ok"]) and not st.session_state.get("pv_basic", False)
    if ts["ok"]:
        st.toggle("Basic (Scapy) view instead of the Wireshark/TShark view", key="pv_basic",
                  help="The basic view uses capture-time Scapy decoding. The default view shows TShark's protocol tree.")
    if mode == MODE_PACKETS:
        if use_ws:
            page_packets_ws(reader, ps, ts)
        else:
            render_tshark_banners(ts, dm, None)
            page_packets(reader, ps)
    else:
        if not use_ws:
            render_tshark_banners(ts, dm, None)
        page_flow(reader, ps, use_ws=use_ws)


# ============================================================================
# Main
# ============================================================================
def main() -> None:
    mode = st.session_state.get("view_mode", MODE_LIVE)
    demo = mode == MODE_DEMO
    inject_css()
    if mode in (MODE_PACKETS, MODE_FLOW):
        render_packet_page(mode, time.time())
        return
    if not demo and st_autorefresh is not None:
        st_autorefresh(interval=REFRESH_MS, key="ids_dashboard_refresh")

    now = time.time()
    if demo:
        res, df = None, demo_frame()
    else:
        res = load_live_feed(CSV_PATH)
        df = res["frame"]
    fs = compute_feed_state(demo, res, now)

    render_sidebar(fs, res, demo, now)
    render_header(mode, fs, df, res, now)
    render_status_notices(fs, res)

    stats = compute_stats(df)
    render_kpis(stats, demo)

    tab_overview, tab_alerts, tab_flows, tab_eval = st.tabs(
        ["Overview", "Alert investigation", "Recent flows", "Model evaluation"])
    with tab_overview:
        render_overview(df, stats, demo)
    with tab_alerts:
        render_alerts(df, demo)
    with tab_flows:
        render_recent(df, demo)
    with tab_eval:
        render_evaluation()


main()
