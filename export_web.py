#!/usr/bin/env python3
"""Export the trained model to the website's browser-runnable JSON bundle.

    ./.venv/bin/python export_web.py
    ./.venv/bin/python export_web.py --out "../Nandia Egch/public/hand-model"

Run this after training (``train.py`` and the browser trainer's Train button do
it automatically). It writes ``gesture-model.json`` + ``gesture-golden.json`` so
the website picks up the retrained model. Spec: keep training improvements
reflected on the site without a server.
"""

from __future__ import annotations

import argparse
import sys

from gesture_tracker.web_export import DEFAULT_WEB_DIR, export_web_model


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Export the gesture model for the website")
    p.add_argument("--model", default="hand_model.joblib")
    p.add_argument("--dataset", default="gestures_dataset.csv")
    p.add_argument(
        "--out",
        default=None,
        help=f"output directory (default: {DEFAULT_WEB_DIR})",
    )
    args = p.parse_args(argv)

    try:
        export_web_model(args.model, args.dataset, args.out)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[web-export] cannot export: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
