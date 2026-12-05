# Live flow IDS

The live IDS builds bidirectional flows from captured packets and scores completed or expired flows with the saved 48-feature model. It does not generate a prediction for each individual packet. Its feature calculations are experimental and have not been proven to reproduce every CICFlowMeter version bit-for-bit; treat the predictions as experimental.

For the working macOS setup, `uv` environment, live capture command, dashboard, packet store, and troubleshooting, follow the project [README](../README.md).

Run commands from the project root and use `live_ids/live_ids.py`. The `--packet-dir` passed to capture must match the dashboard's `AI_NIDS_PACKET_DIR` setting for Packet Inspector and Flow Investigation to show the captured traffic.
