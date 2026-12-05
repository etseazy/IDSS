#!/usr/bin/env python3
"""Custom CIC-IDS2017 48-feature live/replay IDS prototype.

This is an engineering prototype, not a claim of bit-for-bit CICFlowMeter parity.
It creates bidirectional TCP/UDP flows with CIC-IDS2017-style feature names/units,
then calls the user's saved sklearn pipeline. Use only on networks you own or have
permission to monitor.
"""
from __future__ import annotations
import argparse, json, math, signal, sys, time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
try:
    from scapy.all import IP, IPv6, TCP, UDP, PcapReader, sniff
    SCAPY_AVAILABLE = True
except ImportError:
    IP = IPv6 = TCP = UDP = PcapReader = sniff = None
    SCAPY_AVAILABLE = False

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent))
sys.path.insert(0, str(BASE))
import joblib
try:  # Packet Inspection Engine (Component A) - optional, independent of the model/schema
    from packet_inspector import PacketInspector, RetentionConfig, StoreLockedError
    PACKET_INSPECTION_AVAILABLE = True
except ImportError as _exc:  # e.g. Scapy missing
    PacketInspector = RetentionConfig = StoreLockedError = None
    PACKET_INSPECTION_AVAILABLE = False
    _PACKET_IMPORT_ERROR = str(_exc)

MODEL_PATH = BASE / 'ids_v1_pipeline.joblib'
META_PATH = BASE / 'ids_v1_metadata.json'
SCHEMA_PATH = BASE / 'ids_v1_feature_schema.json'

with open(SCHEMA_PATH, encoding='utf-8') as f:
    FEATURE_SCHEMA = json.load(f)['feature_schema']
with open(META_PATH, encoding='utf-8') as f:
    THRESHOLD = float(json.load(f)['decision_threshold'])

# CICFlowMeter-like active/idle segmentation threshold. The exact implementation
# differs among CICFlowMeter versions; treat these as prototype parameters.
ACTIVE_IDLE_GAP_US = 1_000_000.0
FLOW_IDLE_TIMEOUT_S = 15.0
FLOW_ACTIVE_TIMEOUT_S = 120.0
LIVE_CAPTURE_POLL_S = 1.0
LIVE_STATUS_INTERVAL_S = 10.0


def _std(values):
    return float(np.std(values, ddof=0)) if values else 0.0

def _mean(values):
    return float(np.mean(values)) if values else 0.0

def _safe_rate(n, duration_us):
    return float(n * 1_000_000.0 / duration_us) if duration_us > 0 else 0.0

def _flag(pkt, name):
    return int(name in str(pkt[TCP].flags)) if SCAPY_AVAILABLE and TCP in pkt else 0

def _packet_length(pkt):
    # CIC-IDS2017's CSV is based on IP-layer packet lengths, not Ethernet frame size.
    if not SCAPY_AVAILABLE:
        raise RuntimeError('Scapy is required for packet parsing. Install requirements.txt')
    if IP in pkt:
        return int(pkt[IP].len or len(pkt[IP]))
    if IPv6 in pkt:
        return int(40 + len(pkt[IPv6].payload))
    return len(pkt)

def _ip_endpoints(pkt):
    if not SCAPY_AVAILABLE:
        raise RuntimeError('Scapy is required for packet parsing. Install requirements.txt')
    if IP in pkt:
        return pkt[IP].src, pkt[IP].dst, int(pkt[IP].proto)
    if IPv6 in pkt:
        return pkt[IPv6].src, pkt[IPv6].dst, int(pkt[IPv6].nh)
    return None

def _ports(pkt):
    if not SCAPY_AVAILABLE:
        raise RuntimeError('Scapy is required for packet parsing. Install requirements.txt')
    if TCP in pkt:
        return int(pkt[TCP].sport), int(pkt[TCP].dport), 'TCP'
    if UDP in pkt:
        return int(pkt[UDP].sport), int(pkt[UDP].dport), 'UDP'
    return None

def _payload_len(pkt):
    if not SCAPY_AVAILABLE:
        raise RuntimeError('Scapy is required for packet parsing. Install requirements.txt')
    if TCP in pkt:
        return len(bytes(pkt[TCP].payload))
    if UDP in pkt:
        return len(bytes(pkt[UDP].payload))
    return 0

@dataclass
class Flow:
    key: tuple
    first_src: tuple
    first_dst: tuple
    first_ts: float
    last_ts: float
    packets: list = field(default_factory=list)
    fwd_lens: list = field(default_factory=list)
    bwd_lens: list = field(default_factory=list)
    fwd_headers: list = field(default_factory=list)
    bwd_headers: list = field(default_factory=list)
    fwd_iat: list = field(default_factory=list)
    bwd_iat: list = field(default_factory=list)
    all_iat: list = field(default_factory=list)
    all_lens: list = field(default_factory=list)
    all_times: list = field(default_factory=list)
    active_periods: list = field(default_factory=list)
    idle_periods: list = field(default_factory=list)
    last_fwd_ts: float | None = None
    last_bwd_ts: float | None = None
    last_packet_ts: float | None = None
    fwd_bytes: int = 0
    bwd_bytes: int = 0
    fwd_count: int = 0
    bwd_count: int = 0
    fwd_psh: int = 0
    fwd_urg: int = 0
    fin: int = 0
    rst: int = 0
    psh: int = 0
    ack: int = 0
    urg: int = 0
    syn: int = 0
    init_win_fwd: int = 0
    init_win_bwd: int = 0
    have_init_fwd: bool = False
    have_init_bwd: bool = False
    act_data_pkt_fwd: int = 0
    min_seg_size_forward: float = math.inf
    active_start: float | None = None
    uid: int = 0          # unique flow-instance ID (never reused within a capture session)
    generation: int = 0   # 1,2,3... = how many flow instances this 5-tuple has had

    def add(self, pkt, ts):
        ep = _ip_endpoints(pkt); pr = _ports(pkt)
        if not ep or not pr: return
        src_ip, dst_ip, proto = ep
        sport, dport, proto_name = pr
        src = (src_ip, sport); dst = (dst_ip, dport)
        fwd = src == self.first_src and dst == self.first_dst
        length = _packet_length(pkt)
        # Header bytes are IP header + transport header; used as a practical estimate.
        ip_hlen = int(pkt[IP].ihl * 4) if IP in pkt else 40
        trans_hlen = int(pkt[TCP].dataofs * 4) if TCP in pkt and pkt[TCP].dataofs else (8 if UDP in pkt else 0)
        hdr = ip_hlen + trans_hlen
        payload = _payload_len(pkt)
        ts_us = ts * 1_000_000.0
        if self.last_packet_ts is not None:
            gap_us = max(0.0, (ts - self.last_packet_ts) * 1_000_000.0)
            self.all_iat.append(gap_us)
            if gap_us > ACTIVE_IDLE_GAP_US:
                if self.active_start is not None:
                    self.active_periods.append(max(0.0, (self.last_packet_ts-self.active_start)*1e6))
                self.idle_periods.append(gap_us)
                self.active_start = ts
            elif self.active_start is None:
                self.active_start = self.first_ts
        elif self.active_start is None:
            self.active_start = ts
        if fwd:
            self.fwd_count += 1; self.fwd_bytes += length; self.fwd_lens.append(length); self.fwd_headers.append(hdr)
            if self.last_fwd_ts is not None: self.fwd_iat.append(max(0.0,(ts-self.last_fwd_ts)*1e6))
            self.last_fwd_ts = ts
            if TCP in pkt:
                if not self.have_init_fwd: self.init_win_fwd=int(pkt[TCP].window); self.have_init_fwd=True
                self.fwd_psh += _flag(pkt,'P'); self.fwd_urg += _flag(pkt,'U')
                self.min_seg_size_forward=min(self.min_seg_size_forward, float(hdr))
            if payload > 0: self.act_data_pkt_fwd += 1
        else:
            self.bwd_count += 1; self.bwd_bytes += length; self.bwd_lens.append(length); self.bwd_headers.append(hdr)
            if self.last_bwd_ts is not None: self.bwd_iat.append(max(0.0,(ts-self.last_bwd_ts)*1e6))
            self.last_bwd_ts = ts
            if TCP in pkt and not self.have_init_bwd: self.init_win_bwd=int(pkt[TCP].window); self.have_init_bwd=True
        if TCP in pkt:
            self.fin += _flag(pkt,'F'); self.rst += _flag(pkt,'R'); self.psh += _flag(pkt,'P'); self.ack += _flag(pkt,'A'); self.urg += _flag(pkt,'U'); self.syn += _flag(pkt,'S')
        self.all_lens.append(length); self.all_times.append(ts); self.packets.append(pkt)
        self.last_ts=ts; self.last_packet_ts=ts

    def features(self):
        duration_us=max(0.0,(self.last_ts-self.first_ts)*1e6)
        fl=self.fwd_lens; bl=self.bwd_lens; al=self.all_lens
        def stats(v): return (max(v) if v else 0, min(v) if v else 0, _mean(v), _std(v))
        fmax,fmin,fmean,fstd=stats(fl); bmax,bmin,bmean,bstd=stats(bl)
        _,_,_,pstd=stats(al)
        active=list(self.active_periods); idle=list(self.idle_periods)
        if self.active_start is not None and self.last_ts >= self.active_start:
            active.append(max(0.0,(self.last_ts-self.active_start)*1e6))
        # CICFlowMeter-style fields in microseconds; exact timeout segmentation may differ.
        row={
            'Destination Port': int(self.key[3]),
            'Flow Duration': duration_us,
            'Total Fwd Packets': self.fwd_count,
            'Total Backward Packets': self.bwd_count,
            'Total Length of Fwd Packets': self.fwd_bytes,
            'Total Length of Bwd Packets': self.bwd_bytes,
            'Fwd Packet Length Max': fmax, 'Fwd Packet Length Min': fmin,
            'Fwd Packet Length Mean': fmean, 'Fwd Packet Length Std': fstd,
            'Bwd Packet Length Max': bmax, 'Bwd Packet Length Min': bmin,
            'Bwd Packet Length Mean': bmean, 'Bwd Packet Length Std': bstd,
            'Flow Bytes/s': _safe_rate(self.fwd_bytes+self.bwd_bytes,duration_us),
            'Flow Packets/s': _safe_rate(self.fwd_count+self.bwd_count,duration_us),
            'Flow IAT Std': _std(self.all_iat), 'Flow IAT Max': max(self.all_iat) if self.all_iat else 0,
            'Flow IAT Min': min(self.all_iat) if self.all_iat else 0,
            'Fwd IAT Total': sum(self.fwd_iat), 'Fwd IAT Mean': _mean(self.fwd_iat),
            'Fwd IAT Std': _std(self.fwd_iat), 'Fwd IAT Min': min(self.fwd_iat) if self.fwd_iat else 0,
            'Bwd IAT Total': sum(self.bwd_iat), 'Bwd IAT Std': _std(self.bwd_iat),
            'Bwd IAT Min': min(self.bwd_iat) if self.bwd_iat else 0,
            'Fwd PSH Flags': self.fwd_psh, 'Fwd URG Flags': self.fwd_urg,
            'Fwd Header Length': sum(self.fwd_headers), 'Bwd Header Length': sum(self.bwd_headers),
            'Bwd Packets/s': _safe_rate(self.bwd_count,duration_us),
            'Max Packet Length': max(al) if al else 0, 'Packet Length Mean': _mean(al), 'Packet Length Std': pstd,
            'FIN Flag Count': self.fin, 'RST Flag Count': self.rst, 'PSH Flag Count': self.psh,
            'ACK Flag Count': self.ack, 'URG Flag Count': self.urg,
            'Down/Up Ratio': self.bwd_count / self.fwd_count if self.fwd_count else 0,
            'Init_Win_bytes_forward': self.init_win_fwd, 'Init_Win_bytes_backward': self.init_win_bwd,
            'act_data_pkt_fwd': self.act_data_pkt_fwd,
            # Approximation: minimum observed forward IP+transport header size.
            'min_seg_size_forward': 0 if math.isinf(self.min_seg_size_forward) else self.min_seg_size_forward,
            'Active Mean': _mean(active), 'Active Std': _std(active),
            'Idle Mean': _mean(idle), 'Idle Std': _std(idle),
        }
        # Pipeline selects stored schema order, so dict order is not relied upon.
        return {k: row.get(k, 0) for k in FEATURE_SCHEMA}

class IDS:
    def __init__(self, model_path=MODEL_PATH, threshold=THRESHOLD, idle_timeout=FLOW_IDLE_TIMEOUT_S, active_timeout=FLOW_ACTIVE_TIMEOUT_S, output_csv=None, inspector=None):
        self.inspector=inspector; self.model=None; self.model_error=None
        try:
            self.model=joblib.load(model_path)
        except Exception as exc:
            if inspector is None: raise   # unchanged behaviour: fail fast without the packet inspector
            self.model_error=f'{type(exc).__name__}: {exc}'
            print(f'WARNING: model could not be loaded ({self.model_error}). Running in PACKET-ONLY mode: '
                  'packets and flows are recorded but flows are NOT scored and no CSV rows are written.',flush=True)
        self._flow_seq=0; self._flow_gen={}; self._err_counts={}
        self.threshold=float(threshold); self.idle_timeout=float(idle_timeout); self.active_timeout=float(active_timeout)
        self.flows={}; self.output_csv=Path(output_csv) if output_csv else None
        self.rows=[]; self.count=0
        self.capture_packet_count=0; self.flow_packet_count=0
        if self.output_csv and self.model is not None:
            self.output_csv.parent.mkdir(parents=True, exist_ok=True)
            self.output_csv.write_text(','.join(['timestamp','src_ip','src_port','dst_ip','dst_port','protocol','attack_probability','prediction','label']+FEATURE_SCHEMA)+'\n',encoding='utf-8')

    def packet(self,pkt):
        self.capture_packet_count+=1
        ep=_ip_endpoints(pkt); pr=_ports(pkt)
        if not ep or not pr: return
        self.flow_packet_count+=1
        src_ip,dst_ip,proto=ep; sport,dport,proto_name=pr
        # Canonical bidirectional key, retaining first-seen direction separately.
        a=(src_ip,sport); b=(dst_ip,dport)
        pair=tuple(sorted([a,b]))
        key=(proto_name,proto,pair)
        ts=float(getattr(pkt,'time',time.time()))
        # Expire stale flows BEFORE assigning this packet, so a new flow starts
        # after an idle timeout rather than inheriting the previous flow's state.
        self.expire(ts, force=False)
        flow=self.flows.get(key)
        if flow is None:
            flow=Flow(key=(proto_name,proto,src_ip,dport),first_src=a,first_dst=b,first_ts=ts,last_ts=ts)
            self._flow_seq+=1; self._flow_gen[key]=self._flow_gen.get(key,0)+1
            flow.uid=self._flow_seq; flow.generation=self._flow_gen[key]
            self.flows[key]=flow
        flow.add(pkt,ts)
        return flow, (a==flow.first_src and b==flow.first_dst)   # (flow instance, packet is initiator->responder)

    # ---- single Scapy callback: fans out to flow IDS and packet inspector, each isolated ----
    def on_packet(self,pkt):
        assignment=None
        try:
            res=self.packet(pkt)
            if res: assignment=self._flow_info(*res)
        except Exception as exc:
            self._log_error('flow processing',exc)
        if self.inspector is not None:
            try: self.inspector.ingest(pkt,assignment)
            except Exception as exc: self._log_error('packet inspection',exc)

    def _flow_info(self,flow,fwd=None):
        (proto_name,_p,_a,_d)=flow.key
        return {'flow_uid':flow.uid,'generation':flow.generation,'proto':proto_name,
                'flow_key':'|'.join([proto_name]+[f'{ip}:{pt}' for ip,pt in sorted([flow.first_src,flow.first_dst])]),
                'src_ip':flow.first_src[0],'src_port':flow.first_src[1],'dst_ip':flow.first_dst[0],'dst_port':flow.first_dst[1],
                'first_ts':flow.first_ts,'last_ts':flow.last_ts,'fwd_packets':flow.fwd_count,'bwd_packets':flow.bwd_count,
                'direction':None if fwd is None else ('fwd' if fwd else 'bwd')}

    def _report_flow(self,flow,state,prob=None,pred=None,label=None,note=None):
        if self.inspector is None: return
        try: self.inspector.flow_closed(self._flow_info(flow),state,prob,pred,label,self.threshold,note)
        except Exception as exc: self._log_error('packet inspection',exc)

    def _log_error(self,kind,exc):
        n=self._err_counts[kind]=self._err_counts.get(kind,0)+1
        if n<=3 or n%1000==0:
            print(f'ERROR in {kind} ({type(exc).__name__}: {exc}); capture continues. occurrences={n}',file=sys.stderr,flush=True)

    def close(self):
        if self.inspector is not None:
            try: self.inspector.close()
            except Exception as exc: self._log_error('packet inspection shutdown',exc)

    def expire(self, now=None, force=False):
        now=time.time() if now is None else now
        expired=[]
        for key,flow in list(self.flows.items()):
            if force or (now-flow.last_ts >= self.idle_timeout) or (now-flow.first_ts >= self.active_timeout):
                try:
                    self.score(flow)
                except Exception as exc:
                    self._log_error('flow scoring',exc); self._report_flow(flow,'error',note=f'{type(exc).__name__}: {exc}')
                expired.append(key)
        for key in expired: self.flows.pop(key,None)

    def score(self,flow):
        if self.model is None:   # packet-only mode: no scoring, no CSV
            self._report_flow(flow,'unscored',note=f'model unavailable: {self.model_error}'); return
        feats=flow.features()
        X=pd.DataFrame([feats],columns=FEATURE_SCHEMA)
        prob=float(self.model.predict_proba(X)[0,1]); pred=int(prob>=self.threshold)
        label='ATTACK' if pred else 'BENIGN'
        src_ip,src_port=flow.first_src; dst_ip,dst_port=flow.first_dst
        proto=flow.key[0]; stamp=time.strftime('%Y-%m-%d %H:%M:%S',time.localtime(flow.last_ts))
        self.count+=1
        print(f"[{stamp}] {src_ip}:{src_port} -> {dst_ip}:{dst_port} {proto:<3} | packets={len(flow.packets):4d} | attack_prob={prob:.3f} | {label}",flush=True)
        row={'timestamp':stamp,'src_ip':src_ip,'src_port':src_port,'dst_ip':dst_ip,'dst_port':dst_port,'protocol':proto,'attack_probability':prob,'prediction':pred,'label':label,**feats}
        if self.output_csv:
            pd.DataFrame([row]).to_csv(self.output_csv,mode='a',header=False,index=False)
        self._report_flow(flow,'scored',prob=prob,pred=pred,label=label)

    def run_live(self,iface=None,filter_expr='(ip or ip6) and (tcp or udp)'):
        if not SCAPY_AVAILABLE:
            raise RuntimeError('Scapy is not installed. Run: python -m pip install -r requirements.txt')
        print(
            f"Starting live capture on {iface or 'default interface'}; "
            f"filter={filter_expr!r}; threshold={self.threshold:.3f}. Ctrl+C to stop."
        )
        next_status=time.monotonic()+LIVE_STATUS_INTERVAL_S
        if self.inspector is not None:
            self.inspector.set_capture_info(iface=iface or 'default',bpf_filter=filter_expr or '',mode='live',
                                            model_status='loaded' if self.model is not None else f'unavailable: {self.model_error}',
                                            threshold=self.threshold)
        # Ctrl+C / SIGTERM request a graceful stop (honoured within ~1 s even if Scapy swallows the
        # interrupt inside sniff()); a second signal forces an immediate stop.
        self._stop_requested=False
        def _request_stop(signum,frame):
            if self._stop_requested: raise KeyboardInterrupt
            self._stop_requested=True
        old_handlers={sig:signal.signal(sig,_request_stop) for sig in (signal.SIGINT,signal.SIGTERM)}
        try:
            while not self._stop_requested:
                sniff(
                    iface=iface,
                    filter=filter_expr,
                    prn=self.on_packet,
                    store=False,
                    timeout=LIVE_CAPTURE_POLL_S,
                )
                self.expire(time.time())
                now=time.monotonic()
                if now>=next_status:
                    print(
                        f"Capture status: packets={self.capture_packet_count}, "
                        f"TCP/UDP flow packets={self.flow_packet_count}, "
                        f"open_flows={len(self.flows)}, scored_flows={self.count}",
                        flush=True,
                    )
                    next_status=now+LIVE_STATUS_INTERVAL_S
        except KeyboardInterrupt:
            pass
        finally:
            for sig,handler in old_handlers.items(): signal.signal(sig,handler)
            open_flows=len(self.flows)
            self.expire(force=True)
            print(
                f"Stopped. Captured {self.capture_packet_count} packets "
                f"({self.flow_packet_count} TCP/UDP); flushed {open_flows} open flows; "
                f"scored {self.count} flows."
            )
            self.close()

    def run_pcap(self,path):
        if not SCAPY_AVAILABLE:
            raise RuntimeError('Scapy is not installed. Run: python -m pip install -r requirements.txt')
        print(f"Replaying {path}; threshold={self.threshold:.3f}")
        if self.inspector is not None:
            self.inspector.set_capture_info(iface=f'pcap:{Path(path).name}',bpf_filter='',mode='replay',
                                            model_status='loaded' if self.model is not None else f'unavailable: {self.model_error}',
                                            threshold=self.threshold)
        try:
            with PcapReader(str(path)) as reader:
                for pkt in reader:
                    self.on_packet(pkt)
                # Replay captures instantly; flush all flows at end.
                self.expire(force=True)
        except KeyboardInterrupt:
            self.expire(force=True)
        finally:
            self.close()
        print(f"Replay complete. Scored {self.count} flows.")

def main():
    p=argparse.ArgumentParser(description='Custom live/replay IDS using the saved 48-feature model')
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--live',action='store_true',help='capture live packets')
    g.add_argument('--pcap',help='replay a .pcap/.pcapng file')
    p.add_argument('--iface',help='capture interface (e.g. en0 on macOS, Ethernet on Windows)')
    p.add_argument('--model',default=str(MODEL_PATH))
    p.add_argument('--threshold',type=float,default=THRESHOLD)
    p.add_argument('--idle-timeout',type=float,default=FLOW_IDLE_TIMEOUT_S)
    p.add_argument('--active-timeout',type=float,default=FLOW_ACTIVE_TIMEOUT_S)
    p.add_argument('--csv',default='live_predictions.csv',help='append scored flows to this CSV')
    p.add_argument('--filter',default='(ip or ip6) and (tcp or udp)',help='BPF capture filter. Use "ip or ip6 or arp" to also record ICMP/ARP packets (flow processing ignores them)')
    g2=p.add_argument_group('packet inspector')
    g2.add_argument('--no-packet-store',action='store_true',help='disable the packet inspector (flow IDS only)')
    g2.add_argument('--packet-dir',default=str(BASE/'live_ids'/'packets'),help='packet store directory read by the dashboard')
    g2.add_argument('--retain',choices=['full','headers','metadata'],default='full',help='raw-byte retention: full frames, headers only, or metadata only')
    g2.add_argument('--payload-bytes',type=int,default=1500,help='max payload bytes kept per packet in --retain full')
    g2.add_argument('--max-packets',type=int,default=50000,help='retained packet limit (older packets are evicted)')
    g2.add_argument('--dissect',action='store_true',help='also start the TShark dissection worker (a separate, unprivileged process; needs TShark)')
    g2.add_argument('--tshark-path',default=None,help='explicit tshark executable (else AI_NIDS_TSHARK, PATH, macOS locations)')
    args=p.parse_args()
    inspector=None
    if not args.no_packet_store:
        if not PACKET_INSPECTION_AVAILABLE:
            print(f'WARNING: packet inspector unavailable ({_PACKET_IMPORT_ERROR}); continuing with flow IDS only.',file=sys.stderr)
        else:
            try:
                inspector=PacketInspector(args.packet_dir,RetentionConfig(max_packets=args.max_packets,payload_mode=args.retain,
                                          payload_bytes=args.payload_bytes),iface=args.iface,bpf_filter=args.filter)
            except StoreLockedError as exc:
                sys.exit(f'ERROR: {exc}')
    try:
        ids=IDS(args.model,args.threshold,args.idle_timeout,args.active_timeout,args.csv,inspector=inspector)
    except Exception:
        if inspector is not None: inspector.close()
        raise
    if args.dissect and inspector is not None:   # TShark is optional: failure only disables dissection
        try:
            from tshark_worker import spawn_dissection_worker
            if spawn_dissection_worker(args.packet_dir,args.tshark_path) is not None: print('TShark dissection worker started.',flush=True)
        except Exception as exc:
            print(f'WARNING: TShark dissection not started ({type(exc).__name__}: {exc}); capture continues.',file=sys.stderr)
    if args.live: ids.run_live(args.iface,args.filter or None)   # --filter '' = capture everything (no BPF)
    else: ids.run_pcap(args.pcap)

if __name__=='__main__': main()
