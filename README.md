# AI-NIDS

A Streamlit dashboard for live network-flow predictions, packet inspection, and flow investigation.

## Requirements

- macOS with Python 3.12 and [`uv`](https://docs.astral.sh/uv/)
- Wireshark/TShark for Wireshark-style packet dissection. The packet inspector can still show its basic Scapy view without TShark.
- Permission to capture packets on the selected interface. On macOS, live capture generally needs `sudo`.

From the project directory, create and sync the project environment:

```bash
uv sync
```

`uv run` uses this project environment automatically; you do not need to activate `.venv`.

## Run live capture and dashboard

The dashboard and packet capture run in separate terminals. Run both from the project directory.

Create the packet-store directory as your regular user (not with `sudo`):

```bash
mkdir -p "$HOME/Library/Application Support/AI_ids/packets"
```

**Terminal 1 — dashboard:**

```bash
AI_NIDS_PACKET_DIR="$HOME/Library/Application Support/AI_ids/packets" uv run streamlit run app.py
```

**Terminal 2 — live capture, flow predictions, and packet dissection:**

```bash
sudo .venv/bin/python live_ids/live_ids.py --live --iface en0 --csv live_ids/live_predictions.csv --packet-dir "$HOME/Library/Application Support/AI_ids/packets" --filter "ip or ip6 or arp" --dissect
```

The `--packet-dir` value must match `AI_NIDS_PACKET_DIR` exactly. Live Monitor reads the CSV; Packet Inspector and Flow Investigation read the packet store. As a result, Live Monitor can show predictions even when the packet store is missing or points somewhere else.

The capture process starts the TShark dissection worker when `--dissect` is supplied. Do not start a second worker manually. TShark is optional for capture and flow predictions; install Wireshark/TShark if it is not already available:

```bash
brew install wireshark
tshark --version
```

Flow predictions are emitted when flows complete or expire, usually after about 15 seconds without packets for that flow; they are not per-packet alerts.

### Stop

Press **Ctrl+C** in the capture terminal and then in the dashboard terminal. Do not close the dashboard tab as a substitute for stopping the Streamlit process.

## Troubleshooting

- **Packet Inspector says “No packet store”:** stop the old capture and restart it with the `--packet-dir` above. Confirm the dashboard’s displayed store path is the same. The packet database should appear at:
  `"$HOME/Library/Application Support/AI_ids/packets/packets.sqlite"`.
- **Capture prints `packet inspector unavailable (No module named 'packet_inspector')`:** make sure you are running the project’s `live_ids/live_ids.py` from this checkout, not a copied/older script. The project script adds the repository root to its import path.
- **TShark is available but the dissection worker has not run:** include `--dissect` in the capture command. The capture terminal should report that the worker started. The packet list can fall back to Scapy summaries if TShark is unavailable.
- **Flow Investigation has no flows:** it uses the packet store, not the Live Monitor CSV. Ensure capture is writing to the dashboard’s configured store and allow flows time to complete or expire.

## Offline replay

To score a PCAP without live capture:

```bash
uv run python live_ids/live_ids.py --pcap path/to/capture.pcapng --csv live_ids/live_predictions.csv
```

For live IDS details and the feature/model limitations, see [`live_ids/README_live_ids.md`](live_ids/README_live_ids.md).