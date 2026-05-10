#!/usr/bin/env bash
set -e
python -m src.data
python -m src.train
uvicorn api.main:app --host 0.0.0.0 --port 8000
