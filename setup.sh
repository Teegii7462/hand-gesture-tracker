#!/usr/bin/env bash
# One-shot setup: create a venv, install deps, fetch the MediaPipe model.
set -euo pipefail

PYTHON="${PYTHON:-python3.12}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  PYTHON="python3"
fi

echo "[setup] using $($PYTHON --version)"
"$PYTHON" -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install numpy scikit-learn joblib mediapipe opencv-python pytest

echo "[setup] fetching hand_landmarker.task model"
mkdir -p models
if [ ! -f models/hand_landmarker.task ]; then
  curl -sSL -o models/hand_landmarker.task \
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
fi

echo "[setup] running tests"
./.venv/bin/python -m pytest -q

cat <<'EOF'

[setup] done.

Next steps (train a model on YOUR hand, then use it):
  ./.venv/bin/python webcam_server.py        # open http://localhost:8011
                                             #   record Beckon/Shoo/Nothing -> Train -> use
  # or via CLI:
  ./.venv/bin/python demo.py --record beckon --samples 15
  ./.venv/bin/python demo.py --record shoo --samples 15
  ./.venv/bin/python demo.py --record nothing --samples 15
  ./.venv/bin/python train.py
  ./.venv/bin/python demo.py                 # live detection with the trained model
EOF
