# Contributing

Contributions are welcome, especially for:
- NS-3 blackhole routing callbacks, `WifiPhy` RSSI traces, and `BasicEnergySource` integration
- Measured 4-node Raspberry Pi telemetry and power-draw logs
- Additional open-set anomaly detectors and multi-agent PPO extensions
- Unit tests and CI improvements

## Guidelines
1. Run `pytest -v` and `python3 scripts/verify_worked_calculations.py` before opening a PR.
2. Never commit API keys, shared HMAC keys, `.pem`/`.key` files, or `.env` files.
3. Clearly tag any synthetic/illustrative results vs. measured NS-3 or hardware results.
4. Keep Python 3.9+ compatibility (`from __future__ import annotations`).
