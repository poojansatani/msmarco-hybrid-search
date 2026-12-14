#!/usr/bin/env bash
# Start the web UI, then open http://localhost:8000 in a Windows browser.
cd "$(dirname "$0")"
source .venv/bin/activate
export USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1
exec uvicorn se.app:app --host 127.0.0.1 --port 8000
