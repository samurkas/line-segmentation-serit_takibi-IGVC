#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

python3 lane_follow.py \
  --source usb \
  --usb-name Logitech \
  --device auto \
  --width 1280 \
  --height 720 \
  --fps 30 \
  --fourcc MJPG \
  --base-throttle 0.25
