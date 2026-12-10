#!/usr/bin/env bash
set -euo pipefail

python app.py \
  --device cuda \
  --dtype float16 \
  --width 384 \
  --height 384 \
  --cpu-offload \
  --host 0.0.0.0 \
  --port 7860
