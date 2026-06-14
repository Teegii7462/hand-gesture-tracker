#!/usr/bin/env python3
"""Runnable demo for the hand gesture tracker (Requirement R11).

Modes
-----
* ``python demo.py``                 live detection (window + console)
* ``python demo.py --calibrate``     record reps, tune thresholds, save a profile
* ``python demo.py --record beckon`` record labeled dataset samples to CSV

Flags let you toggle the window and console independently:
``--no-window`` / ``--no-console``.

Controls (live & record): press ``q`` or ``Esc`` to quit.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from gesture_tracker import (
    Calibrator,
    DatasetRecorder,
    DetectorConfig,
    GestureEvent,
    GestureType,
    GestureTracker,
)
from gesture_tracker.calibration import load_config
from gesture_tracker.events import HandSide

DEFAULT_PROFILE = "hand_profile.json"
FLASH_SECONDS = 0.6

# Standard MediaPipe 21-point hand skeleton (the Tasks API no longer exports it).
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),            # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),            # index
    (5, 9), (9, 10), (10, 11), (11, 12),       # middle
    (9, 13), (13, 14), (14, 15), (15, 16),     # ring
    (13, 17), (17, 18), (18, 19), (19, 20),    # pinky
    (0, 17),                                   # palm base
)
_LABEL_TEXT = {
    GestureType.TOWARD_ME: "TOWARD ME",
    GestureType.TOWARD_CAMERA: "TOWARD CAMERA",
}
_LABEL_COLOR = {
    GestureType.TOWARD_ME: (80, 220, 100),
    GestureType.TOWARD_CAMERA: (80, 160, 255),
}


# --------------------------------------------------------------------------- #
# Drawing helpers
# --------------------------------------------------------------------------- #
def _to_pixels(landmarks: np.ndarray, w: int, h: int) -> np.ndarray:
    px = landmarks[:, :2].copy()
    px[:, 0] *= w
    px[:, 1] *= h
    return px.astype(int)


def draw_hand(frame, landmarks: np.ndarray, color: Tuple[int, int, int]) -> None:
    import cv2

    h, w = frame.shape[:2]
    px = _to_pixels(landmarks, w, h)
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, tuple(px[a]), tuple(px[b]), (60, 60, 60), 2)
    for x, y in px:
        cv2.circle(frame, (int(x), int(y)), 4, color, -1)


def draw_overlay(
    frame,
    fps: float,
    flashes: Dict[int, Tuple[GestureEvent, float]],
    now: float,
) -> None:
    import cv2

    h, w = frame.shape[:2]
    cv2.putText(
        frame, f"{fps:4.1f} FPS", (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 2, cv2.LINE_AA,
    )
    y = 70
    for _idx, (event, t_fired) in sorted(flashes.items()):
        if now - t_fired > FLASH_SECONDS:
            continue
        text = f"{_LABEL_TEXT[event.type]}  ({event.handedness.value} {event.confidence:.2f})"
        cv2.putText(
            frame, text, (12, y),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, _LABEL_COLOR[event.type], 3, cv2.LINE_AA,
        )
        y += 48


# --------------------------------------------------------------------------- #
# Camera plumbing
# --------------------------------------------------------------------------- #
class CameraError(RuntimeError):
    """Raised when the webcam cannot be opened or read."""


def open_camera(index: int, width: int, height: int):
    import cv2

    cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    ok = cap.isOpened()
    if ok:
        # Some backends report isOpened() True but fail on the first read.
        ok, _ = cap.read()
    if not ok:
        cap.release()
        raise CameraError(
            f"Could not open camera index {index}.\n"
            "  - On macOS, grant camera access to your terminal app under\n"
            "    System Settings > Privacy & Security > Camera, then re-run.\n"
            "  - Make sure no other app is using the camera.\n"
            "  - Try a different index with --camera 1."
        )
    return cap


def load_profile_config(profile: str) -> DetectorConfig:
    path = Path(profile)
    if path.exists():
        print(f"[profile] loaded calibrated thresholds from {profile}")
        return load_config(path)
    print(f"[profile] none found at {profile}; using sensitive defaults")
    return DetectorConfig()


# --------------------------------------------------------------------------- #
# Live detection
# --------------------------------------------------------------------------- #
def run_live(args: argparse.Namespace) -> int:
    import cv2

    config = load_profile_config(args.profile)
    model = None
    if Path(args.model).exists():
        from gesture_tracker.model import GestureModel

        model = GestureModel.load(args.model)
        print(f"[model] loaded trained model {args.model}")
    else:
        print(f"[model] no model at {args.model}; using heuristic fallback "
              "(train one with the browser app or train.py for real accuracy)")
    tracker = GestureTracker(config=config, max_hands=1, model=model)
    flashes: Dict[int, Tuple[GestureEvent, float]] = {}

    if args.console:
        @tracker.on_gesture
        def _log(event: GestureEvent) -> None:
            print(
                f"[{event.timestamp:8.2f}] {event.type.value:<13} "
                f"hand={event.handedness.value:<5} idx={event.hand_index} "
                f"conf={event.confidence:.2f}"
            )

    cap = open_camera(args.camera, args.width, args.height)
    prev = time.monotonic()
    start = prev
    fps = 0.0
    stop_after = args.seconds if args.seconds and args.seconds > 0 else None
    quit_hint = "press q or Esc to quit" if args.window else "Ctrl-C to quit"
    if stop_after:
        quit_hint += f" (auto-stops after {stop_after:.0f}s)"
    print(f"[live] running — {quit_hint}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[live] failed to read frame", file=sys.stderr)
                break
            frame = cv2.flip(frame, 1)  # selfie view -> handedness matches the user
            now = time.monotonic()
            if stop_after and (now - start) >= stop_after:
                break
            result = tracker.process_frame(frame, timestamp=now)

            for hand in result.hands:
                if not np.isnan(hand.flexion):
                    color = (180, 180, 180)
                    if hand.event is not None:
                        color = _LABEL_COLOR[hand.event.type]
                        flashes[hand.hand_index] = (hand.event, now)
                    draw_hand(frame, hand.landmarks, color)

            dt = now - prev
            prev = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt)

            if args.window:
                draw_overlay(frame, fps, flashes, now)
                cv2.imshow("Hand Gesture Tracker", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        tracker.close()
    return 0


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #
def _capture_rep(cap, source, label_text: str, duration: float, window: bool):
    """Capture a single rep's flexion series for the most-confident hand."""
    import cv2

    samples: List[Tuple[float, float]] = []
    # 3-2-1 countdown
    for n in (3, 2, 1):
        t_end = time.monotonic() + 0.7
        while time.monotonic() < t_end:
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)
            if window:
                cv2.putText(
                    frame, f"{label_text} in {n}", (12, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 200, 255), 3, cv2.LINE_AA,
                )
                cv2.imshow("Calibration", frame)
                cv2.waitKey(1)

    t_end = time.monotonic() + duration
    from gesture_tracker.landmarks import compute_flexion

    while time.monotonic() < t_end:
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.flip(frame, 1)
        now = time.monotonic()
        obs = source.extract(frame)
        if obs:
            best = max(obs, key=lambda o: o.tracking_confidence)
            samples.append((now, compute_flexion(best.landmarks)))
            draw_hand(frame, best.landmarks, (80, 220, 100))
        if window:
            cv2.putText(
                frame, f"{label_text} NOW", (12, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (80, 220, 100), 3, cv2.LINE_AA,
            )
            cv2.imshow("Calibration", frame)
            cv2.waitKey(1)
    return samples


def run_calibrate(args: argparse.Namespace) -> int:
    import cv2

    from gesture_tracker.camera import MediaPipeHandSource

    source = MediaPipeHandSource(max_hands=1)
    cap = open_camera(args.camera, args.width, args.height)
    calibrator = Calibrator()
    plan = [(GestureType.TOWARD_ME, "BECKON")] * args.reps
    plan += [(GestureType.TOWARD_CAMERA, "SHOO")] * args.reps

    print(f"[calibrate] {args.reps} beckons + {args.reps} shoos; follow the prompts")
    try:
        for i, (gtype, text) in enumerate(plan, start=1):
            print(f"[calibrate] rep {i}/{len(plan)}: {text}")
            samples = _capture_rep(cap, source, f"{text} ({i}/{len(plan)})", 2.0, args.window)
            calibrator.add_rep(gtype, samples)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        source.close()

    if calibrator.rep_count == 0:
        print("[calibrate] no usable reps captured; aborting", file=sys.stderr)
        return 1
    config = calibrator.save(args.profile)
    print(
        f"[calibrate] saved {args.profile}: "
        f"curl_delta_threshold={config.curl_delta_threshold:.3f} "
        f"speed_threshold={config.speed_threshold:.3f}"
    )
    return 0


# --------------------------------------------------------------------------- #
# Dataset recording
# --------------------------------------------------------------------------- #
def run_record(args: argparse.Namespace) -> int:
    import cv2

    from gesture_tracker.camera import MediaPipeHandSource

    source = MediaPipeHandSource(max_hands=1)
    cap = open_camera(args.camera, args.width, args.height)
    recorder = DatasetRecorder(args.dataset)
    print(
        f"[record] label='{args.record}' -> {args.dataset}; "
        f"capturing {args.samples} samples of ~{args.sample_seconds:.1f}s each"
    )
    try:
        for i in range(1, args.samples + 1):
            print(f"[record] sample {i}/{args.samples}: '{args.record}'")
            frames: List[Tuple[float, np.ndarray]] = []
            side = HandSide.RIGHT
            t_end = time.monotonic() + args.sample_seconds
            while time.monotonic() < t_end:
                ok, frame = cap.read()
                if not ok:
                    continue
                frame = cv2.flip(frame, 1)
                obs = source.extract(frame)
                if obs:
                    best = max(obs, key=lambda o: o.tracking_confidence)
                    frames.append((time.monotonic(), best.landmarks))
                    side = best.handedness
                    draw_hand(frame, best.landmarks, (80, 160, 255))
                if args.window:
                    cv2.putText(
                        frame, f"REC '{args.record}' {i}/{args.samples}", (12, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (80, 160, 255), 3, cv2.LINE_AA,
                    )
                    cv2.imshow("Dataset Recording", frame)
                    if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                        raise KeyboardInterrupt
            if frames:
                recorder.record_sample(args.record, side, frames)
    except KeyboardInterrupt:
        print("[record] stopped early")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        source.close()
    print(f"[record] done -> {args.dataset}")
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Hand gesture tracker demo")
    p.add_argument("--camera", type=int, default=0, help="camera index")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--profile", default=DEFAULT_PROFILE, help="calibration profile path")
    p.add_argument("--model", default="hand_model.joblib", help="trained model path")

    window = p.add_mutually_exclusive_group()
    window.add_argument("--window", dest="window", action="store_true")
    window.add_argument("--no-window", dest="window", action="store_false")
    p.set_defaults(window=True)

    console = p.add_mutually_exclusive_group()
    console.add_argument("--console", dest="console", action="store_true")
    console.add_argument("--no-console", dest="console", action="store_false")
    p.set_defaults(console=True)

    p.add_argument("--calibrate", action="store_true", help="run calibration")
    p.add_argument("--reps", type=int, default=8, help="reps per gesture when calibrating")

    p.add_argument("--seconds", type=float, default=0.0,
                   help="auto-stop live detection after N seconds (0 = run until quit)")

    p.add_argument("--record", metavar="LABEL", help="record dataset samples (beckon|shoo|nothing)")
    p.add_argument("--dataset", default="gestures_dataset.csv", help="dataset CSV path")
    p.add_argument("--samples", type=int, default=10, help="number of samples to record")
    p.add_argument("--sample-seconds", type=float, default=2.0, dest="sample_seconds")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.calibrate:
            return run_calibrate(args)
        if args.record:
            return run_record(args)
        return run_live(args)
    except CameraError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[live] stopped")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
