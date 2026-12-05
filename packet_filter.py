"""Small, documented subset of Wireshark-style display filters, compiled to SQL.

This is NOT full Wireshark display-filter syntax. Only what is listed in
``FILTER_HELP`` is supported; anything else raises ``FilterError`` with a message
instead of being silently ignored. Every user-supplied value is bound as an SQL
parameter (never interpolated), and field names come from a fixed whitelist.

Component A (packet inspection): no ML model, no flow-feature schema.
"""
from __future__ import annotations

import ipaddress
import re

__all__ = ["FilterError", "compile_expression", "build_where", "FILTER_HELP", "TCP_FLAG_LETTERS"]


class FilterError(ValueError):
    """Raised for filter expressions outside the supported subset."""


TCP_FLAG_LETTERS = {"fin": "F", "syn": "S", "rst": "R", "psh": "P", "ack": "A", "urg": "U",
                    "ece": "E", "cwr": "C"}

FILTER_HELP = """\
**Supported display-filter subset** (case-insensitive keywords; not full Wireshark syntax)

| Form | Example |
|---|---|
| Protocol keyword | `tcp`, `udp`, `icmp`, `icmpv6`, `arp`, `dns`, `http`, `tls`, `ip`, `ipv6` |
| IP address | `ip.src == 192.168.1.10`, `ip.dst == 10.0.0.5`, `ip.addr == 10.0.0.5` (also `ipv6.src/dst/addr`) |
| Ports | `tcp.port == 443`, `tcp.srcport == 51000`, `udp.dstport == 53` |
| Frame | `frame.len > 100`, `frame.number == 42` (operators `== != < <= > >=`) |
| TCP flags | `tcp.flags.syn == 1`, `tcp.flags.rst`, `tcp.flags.ack == 0` |
| Flow instance | `flow.id == 12` (this tool's flow-instance ID) |
| Logic | `and` / `&&`, `or` / `||`, `not` / `!`, parentheses |

`http` and `tls` are **heuristics on payload bytes** (request/status line, TLS record header),
not full protocol dissection. Not supported: `contains`, `matches`, `in {..}`, CIDR ranges,
slices, relative sequence numbers, and any field not listed above.
"""

_TOKEN = re.compile(r"\s*(==|!=|>=|<=|&&|\|\||[()<>!]|\"[^\"]*\"|'[^']*'|[^\s()=!<>&|]+)")

_PROTO_KEYWORDS = {
    "tcp": ("p.proto = ?", ["TCP"]), "udp": ("p.proto = ?", ["UDP"]),
    "icmp": ("p.proto = ?", ["ICMP"]), "icmpv6": ("p.proto = ?", ["ICMPv6"]),
    "arp": ("p.proto = ?", ["ARP"]),
    "dns": ("p.app_proto = ?", ["DNS"]), "http": ("p.app_proto = ?", ["HTTP"]),
    "tls": ("p.app_proto = ?", ["TLS"]),
    "ip": ("p.ip_ver = 4", []), "ipv6": ("p.ip_ver = 6", []),
}

_NUM_OPS = {"==": "=", "!=": "!=", "<": "<", "<=": "<=", ">": ">", ">=": ">="}


def _tokenise(text: str) -> list[str]:
    tokens, pos = [], 0
    text = text.strip()
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m:
            raise FilterError(f"Unexpected character near: {text[pos:pos + 12]!r}")
        tokens.append(m.group(1))
        pos = m.end()
    return tokens


def _unquote(word: str) -> str:
    if len(word) >= 2 and word[0] == word[-1] and word[0] in "\"'":
        return word[1:-1]
    return word


def _norm_ip(value: str) -> str:
    try:
        return str(ipaddress.ip_address(_unquote(value)))
    except ValueError:
        raise FilterError(f"Not a valid IP address: {value!r}") from None


def _to_int(value: str, field: str) -> int:
    try:
        return int(_unquote(value), 0)
    except ValueError:
        raise FilterError(f"{field} expects an integer, got {value!r}") from None


class _Parser:
    def __init__(self, tokens: list[str]):
        self.t, self.i = tokens, 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def take(self):
        tok = self.peek()
        if tok is None:
            raise FilterError("Unexpected end of expression")
        self.i += 1
        return tok

    def parse(self):
        node = self.or_()
        if self.peek() is not None:
            raise FilterError(f"Unexpected token: {self.peek()!r}")
        return node

    def or_(self):
        parts = [self.and_()]
        while (self.peek() or "").lower() in ("or", "||"):
            self.take(); parts.append(self.and_())
        return self._join(parts, "OR")

    def and_(self):
        parts = [self.not_()]
        while (self.peek() or "").lower() in ("and", "&&"):
            self.take(); parts.append(self.not_())
        return self._join(parts, "AND")

    def not_(self):
        if (self.peek() or "").lower() in ("not", "!"):
            self.take()
            sql, params = self.not_()
            return f"NOT ({sql})", params
        return self.atom()

    @staticmethod
    def _join(parts, op):
        if len(parts) == 1:
            return parts[0]
        return "(" + f" {op} ".join(p[0] for p in parts) + ")", [x for p in parts for x in p[1]]

    def atom(self):
        tok = self.take()
        if tok == "(":
            node = self.or_()
            if self.take() != ")":
                raise FilterError("Missing closing parenthesis")
            return node
        field = tok.lower()
        nxt = self.peek()
        if nxt in _NUM_OPS:
            op = self.take()
            value = self.take()
            return self.compare(field, op, value)
        return self.bare(field)

    # ------------------------------------------------------------------ semantics
    def bare(self, field: str):
        if field in _PROTO_KEYWORDS:
            sql, params = _PROTO_KEYWORDS[field]
            return f"({sql})", list(params)
        flag = self._flag(field)
        if flag:
            return "(p.proto = 'TCP' AND p.tcp_flags LIKE ?)", [f"%{flag}%"]
        raise FilterError(f"Unsupported field or keyword: {field!r}. See the filter help for the supported subset.")

    @staticmethod
    def _flag(field: str):
        m = re.fullmatch(r"tcp\.flags\.(\w+)", field)
        if m and m.group(1) in TCP_FLAG_LETTERS:
            return TCP_FLAG_LETTERS[m.group(1)]
        return None

    def compare(self, field: str, op: str, value: str):
        flag = self._flag(field)
        if flag:
            truth = _unquote(value).lower() in ("1", "true")
            falsy = _unquote(value).lower() in ("0", "false")
            if op not in ("==", "!=") or not (truth or falsy):
                raise FilterError("TCP flag fields only support == / != with 1 or 0")
            present = truth if op == "==" else falsy
            clause = "(p.proto = 'TCP' AND p.tcp_flags LIKE ?)"
            return (clause if present else f"NOT {clause}"), [f"%{flag}%"]

        m = re.fullmatch(r"(ip|ipv6)\.(src|dst|addr)", field)
        if m:
            if op not in ("==", "!="):
                raise FilterError(f"{field} only supports == and !=")
            ver = 4 if m.group(1) == "ip" else 6
            ip = _norm_ip(value)
            if ipaddress.ip_address(ip).version != ver:
                raise FilterError(f"{field} expects an IPv{ver} address")
            cols = {"src": ["p.src_ip"], "dst": ["p.dst_ip"], "addr": ["p.src_ip", "p.dst_ip"]}[m.group(2)]
            eq = " OR ".join(f"{c} = ?" for c in cols)
            sql = f"(p.ip_ver = {ver} AND ({eq}))"
            if op == "!=":
                sql = f"(p.ip_ver = {ver} AND NOT ({eq}))"
            return sql, [ip] * len(cols)

        m = re.fullmatch(r"(tcp|udp)\.(port|srcport|dstport)", field)
        if m:
            proto = m.group(1).upper()
            port = _to_int(value, field)
            if not 0 <= port <= 65535:
                raise FilterError("Port must be between 0 and 65535")
            cols = {"port": ["p.src_port", "p.dst_port"], "srcport": ["p.src_port"],
                    "dstport": ["p.dst_port"]}[m.group(2)]
            if op in ("==", "!="):
                eq = " OR ".join(f"{c} = ?" for c in cols)
                inner = f"({eq})" if op == "==" else f"NOT ({eq})"
                return f"(p.proto = '{proto}' AND {inner})", [port] * len(cols)
            if len(cols) != 1:
                raise FilterError(f"{field} only supports == and !=")
            return f"(p.proto = '{proto}' AND {cols[0]} {_NUM_OPS[op]} ?)", [port]

        numeric = {"frame.len": "p.wirelen", "frame.number": "p.id", "flow.id": "p.flow_uid"}
        if field in numeric:
            return f"({numeric[field]} {_NUM_OPS[op]} ?)", [_to_int(value, field)]

        raise FilterError(f"Unsupported field: {field!r}. See the filter help for the supported subset.")


def compile_expression(expr: str) -> tuple[str, list]:
    """Compile a display-filter expression to ``(sql_fragment, params)``."""
    if not expr or not expr.strip():
        return "1=1", []
    return _Parser(_tokenise(expr)).parse()


def _like(value: str) -> str:
    esc = value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{esc}%"


def build_where(expression: str = "", *, src_ip: str = "", dst_ip: str = "", src_port=None, dst_port=None,
                protocols=None, flags_all=None, min_len=None, max_len=None, flow_uid=None,
                verdict: str = "any", max_id=None) -> tuple[str, list]:
    """Combine an expression with structured filters. Tables: packets=p, flows=f (LEFT JOIN)."""
    clauses, params = [], []
    sql, p = compile_expression(expression)
    clauses.append(sql); params += p
    if src_ip.strip():
        clauses.append("p.src_ip LIKE ? ESCAPE '\\'"); params.append(_like(src_ip.strip()))
    if dst_ip.strip():
        clauses.append("p.dst_ip LIKE ? ESCAPE '\\'"); params.append(_like(dst_ip.strip()))
    if src_port not in (None, ""):
        clauses.append("p.src_port = ?"); params.append(int(src_port))
    if dst_port not in (None, ""):
        clauses.append("p.dst_port = ?"); params.append(int(dst_port))
    if protocols:
        marks = ",".join("?" * len(protocols))
        clauses.append(f"(p.proto IN ({marks}) OR p.app_proto IN ({marks}))")
        params += list(protocols) * 2
    for name in flags_all or []:
        letter = TCP_FLAG_LETTERS.get(name.lower())
        if not letter:
            raise FilterError(f"Unknown TCP flag: {name!r}")
        clauses.append("(p.proto = 'TCP' AND p.tcp_flags LIKE ?)"); params.append(f"%{letter}%")
    if min_len not in (None, ""):
        clauses.append("p.wirelen >= ?"); params.append(int(min_len))
    if max_len not in (None, ""):
        clauses.append("p.wirelen <= ?"); params.append(int(max_len))
    if flow_uid not in (None, ""):
        clauses.append("p.flow_uid = ?"); params.append(int(flow_uid))
    verdict = (verdict or "any").lower()
    if verdict == "suspicious":
        clauses.append("f.label = 'ATTACK'")
    elif verdict == "benign":
        clauses.append("f.label = 'BENIGN'")
    elif verdict == "unscored":
        clauses.append("(p.flow_uid IS NOT NULL AND f.label IS NULL)")
    elif verdict == "noflow":
        clauses.append("p.flow_uid IS NULL")
    elif verdict != "any":
        raise FilterError(f"Unknown verdict filter: {verdict!r}")
    if max_id is not None:
        clauses.append("p.id <= ?"); params.append(int(max_id))
    return " AND ".join(f"({c})" for c in clauses), params
