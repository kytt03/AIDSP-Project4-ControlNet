#!/usr/bin/env bash
set -euo pipefail

IMAGE_NAME="${IMAGE_NAME:-project4-controlnet}"

mkdir -p outputs .cache/huggingface

VIDEO_ARGS=()
if [ -e /dev/video0 ]; then
  VIDEO_ARGS+=(--device /dev/video0:/dev/video0)
fi

docker run --rm -it \
  --runtime nvidia \
  --network host \
  "${VIDEO_ARGS[@]}" \
  -e HF_HOME=/workspace/.cache/huggingface \
  -e TRANSFORMERS_CACHE=/workspace/.cache/huggingface \
  -e DIFFUSERS_CACHE=/workspace/.cache/huggingface \
  -v "$(pwd)/outputs:/workspace/project4/outputs" \
  -v "$(pwd)/.cache/huggingface:/workspace/.cache/huggingface" \
  "${IMAGE_NAME}"
