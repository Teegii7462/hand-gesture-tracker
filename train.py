#!/usr/bin/env python3
"""Train the gesture classifier from a recorded dataset.

    ./.venv/bin/python train.py                       # uses gestures_dataset.csv
    ./.venv/bin/python train.py --dataset my.csv --model my_model.joblib

Records are collected with the browser app (webcam_server.py) or
`demo.py --record <label>`.
"""

from __future__ import annotations

import argparse
import sys

from gesture_tracker.training import train_from_dataset
from gesture_tracker.web_export import try_export_web_model


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Train the hand-gesture model")
    p.add_argument("--dataset", default="gestures_dataset.csv")
    p.add_argument("--model", default="hand_model.joblib")
    p.add_argument("--stride", type=int, default=4)
    p.add_argument(
        "--web-out",
        default=None,
        help="website hand-model dir to export to (default: sibling portfolio site)",
    )
    p.add_argument(
        "--no-web-export",
        action="store_true",
        help="skip writing the browser model bundle",
    )
    args = p.parse_args(argv)

    try:
        model, report = train_from_dataset(args.dataset, stride=args.stride)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[train] cannot train: {exc}", file=sys.stderr)
        return 1

    model.save(args.model)
    print(f"[train] windows={report['n_windows']}  classes={report['class_counts']}")
    acc = report.get("heldout_accuracy")
    if acc is not None:
        print(f"[train] held-out accuracy: {acc:.1%}  (on {report['test_n']} windows)")
    else:
        print("[train] not enough data for a held-out split; trained on all windows")
    print(f"[train] saved model -> {args.model}")

    # Keep the website in sync: re-export the browser model bundle every train.
    if not args.no_web_export:
        try_export_web_model(args.model, args.dataset, args.web_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
