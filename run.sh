#!/usr/bin/env bash
# Start the EiPi Virtual Trial Room backend.
set -e
cd "$(dirname "$0")"
pip install -r requirements.txt --break-system-packages 2>/dev/null || pip install -r requirements.txt
[ -f .env ] && export $(grep -v '^#' .env | xargs) || true
echo "Starting on http://127.0.0.1:8000  (docs at /docs)"
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
