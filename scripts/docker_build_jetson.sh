#!/usr/bin/env bash
set -euo pipefail

BASE_IMAGE="${BASE_IMAGE:-nvcr.io/nvidia/l4t-pytorch:r35.3.1-pth2.0-py3}"
IMAGE_NAME="${IMAGE_NAME:-project4-controlnet}"

docker build \
  --build-arg BASE_IMAGE="${BASE_IMAGE}" \
  -f Dockerfile.jetson \
  -t "${IMAGE_NAME}" \
  .
