#!/usr/bin/env python3
"""Browser app: record your gestures, train a model, and use it live.

    ./.venv/bin/python webcam_server.py
    # open http://localhost:8011

Workflow in the page:
    1. Record samples for each class (Beckon / Shoo / Nothing) from your own hand.
    2. Click Train. The model trains in seconds and is loaded live immediately.
    3. Beckon / shoo at the camera and watch it fire.

Everything stays on localhost; the dataset and model are saved as local files.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from gesture_tracker import (
    DatasetRecorder,
    DetectorConfig,
    GestureEvent,
    GestureTracker,
    GestureType,
)
from gesture_tracker.camera import MediaPipeHandSource
from gesture_tracker.dataset import LABELS, load_dataset
from gesture_tracker.model import GestureModel
from gesture_tracker.training import train_from_dataset
from gesture_tracker.web_export import try_export_web_model

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)
LABEL_TEXT = {GestureType.TOWARD_ME: "TOWARD ME  (beckon)",
              GestureType.TOWARD_CAMERA: "TOWARD CAMERA  (shoo)"}
LABEL_COLOR = {GestureType.TOWARD_ME: (90, 230, 110),
               GestureType.TOWARD_CAMERA: (90, 170, 255)}
REC_COLOR = (90, 120, 255)
FLASH_SECONDS = 1.0


class _Recording:
    def __init__(self, label: str, seconds: float) -> None:
        self.label = label
        self.end = time.monotonic() + seconds
        self.frames: List[Tuple[float, np.ndarray]] = []
        self.side = None


class TrackerView:
    def __init__(self, camera: int, width: int, height: int,
                 dataset_path: str, model_path: str,
                 web_out: Optional[str] = None) -> None:
        self.camera = camera
        self.width = width
        self.height = height
        self.dataset_path = dataset_path
        self.model_path = model_path
        self.web_out = web_out  # website hand-model dir (None -> sibling default)

        self._config = DetectorConfig()
        self._tracker_lock = threading.Lock()
        self._tracker = self._build_tracker(self._load_model())
        self._recorder = DatasetRecorder(dataset_path)

        self._lock = threading.Lock()
        self._jpeg: Optional[bytes] = None
        self._flash: Dict[int, Tuple[GestureEvent, float]] = {}
        self._events: Deque[GestureEvent] = deque(maxlen=8)
        self._rec: Optional[_Recording] = None
        self._counts: Dict[str, int] = self._init_counts()
        self._training = False
        self._train_report: Optional[dict] = None
        self._train_error: Optional[str] = None

        self._running = False
        self.frames = 0
        self.hand_frames = 0
        self.fps = 0.0
        self.error: Optional[str] = None
        self._source: Optional[MediaPipeHandSource] = None

    # -- model / tracker ------------------------------------------------------
    def _load_model(self) -> Optional[GestureModel]:
        if Path(self.model_path).exists():
            try:
                model = GestureModel.load(self.model_path)
                print(f"[server] loaded model {self.model_path}")
                return model
            except Exception as exc:  # corrupt/incompatible model file
                print(f"[server] could not load model: {exc}")
        return None

    def _build_tracker(self, model: Optional[GestureModel]) -> GestureTracker:
        tracker = GestureTracker(config=self._config, max_hands=1, model=model)
        tracker.on_gesture(self._on_gesture)
        self.model_trained = model is not None
        return tracker

    def _init_counts(self) -> Dict[str, int]:
        counts = {lbl: 0 for lbl in LABELS}
        if Path(self.dataset_path).exists():
            for s in load_dataset(self.dataset_path):
                counts[s["label"]] = counts.get(s["label"], 0) + 1
        return counts

    def _on_gesture(self, event: GestureEvent) -> None:
        self._flash[event.hand_index] = (event, time.monotonic())
        self._events.appendleft(event)
        print(f"[gesture] {event.type.value:<13} {event.handedness.value} "
              f"conf={event.confidence:.2f}")

    # -- public actions (called from HTTP threads) ----------------------------
    def start_recording(self, label: str, seconds: float) -> Tuple[bool, str]:
        if label not in LABELS:
            return False, f"unknown label {label!r}"
        with self._lock:
            if self._rec is not None:
                return False, "already recording"
            self._rec = _Recording(label, seconds)
        return True, "recording"

    def train(self) -> dict:
        with self._lock:
            if self._training:
                return {"ok": False, "error": "already training"}
            self._training = True
            self._train_error = None
        try:
            model, report = train_from_dataset(self.dataset_path)
            model.save(self.model_path)
            new_tracker = self._build_tracker(model)
            with self._tracker_lock:
                self._tracker = new_tracker
            # Keep the website in sync: re-export the browser bundle on every train.
            try_export_web_model(self.model_path, self.dataset_path, self.web_out)
            with self._lock:
                self._train_report = report
            return {"ok": True, "report": report}
        except Exception as exc:
            with self._lock:
                self._train_error = str(exc)
            return {"ok": False, "error": str(exc)}
        finally:
            with self._lock:
                self._training = False

    # -- capture loop ---------------------------------------------------------
    def start(self) -> None:
        self._running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def stop(self) -> None:
        self._running = False

    def _open_camera(self):
        cap = cv2.VideoCapture(self.camera)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        if not (cap.isOpened() and cap.read()[0]):
            cap.release()
            self.error = (
                f"Could not open camera {self.camera}. On macOS grant camera access "
                "to your terminal in System Settings > Privacy & Security > Camera."
            )
            return None
        return cap

    def _loop(self) -> None:
        cap = self._open_camera()
        if cap is None:
            return
        self._source = MediaPipeHandSource(max_hands=1)
        prev = time.monotonic()
        while self._running:
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)
            now = time.monotonic()
            obs = self._source.extract(frame)
            self.frames += 1
            if obs:
                self.hand_frames += 1
            best = max(obs, key=lambda o: o.tracking_confidence) if obs else None

            if self._rec is not None:
                self._handle_recording(frame, best, now)
            else:
                with self._tracker_lock:
                    result = self._tracker.process_landmarks(now, obs)
                self._draw_live(frame, result, bool(obs), now)

            dt = now - prev
            prev = now
            if dt > 0:
                self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt)

            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                with self._lock:
                    self._jpeg = buf.tobytes()
        cap.release()
        if self._source:
            self._source.close()

    def _handle_recording(self, frame, best, now) -> None:
        rec = self._rec
        assert rec is not None
        if best is not None:
            rec.frames.append((now, best.landmarks))
            rec.side = best.handedness
            self._draw_hand(frame, best.landmarks, REC_COLOR)
        remaining = max(0.0, rec.end - now)
        self._banner(frame, f"REC {rec.label.upper()}  {remaining:0.1f}s", REC_COLOR)
        if now >= rec.end:
            if len(rec.frames) >= 4 and rec.side is not None:
                self._recorder.record_sample(rec.label, rec.side, rec.frames)
                with self._lock:
                    self._counts[rec.label] = self._counts.get(rec.label, 0) + 1
            with self._lock:
                self._rec = None

    # -- drawing --------------------------------------------------------------
    def _draw_live(self, frame, result, hand_present, now) -> None:
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (w, 40), (24, 24, 28), -1)
        cv2.putText(frame, f"{self.fps:4.1f} FPS", (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (230, 230, 230), 2, cv2.LINE_AA)
        side_txt = ""
        for hand in result.hands:
            if not np.isnan(hand.flexion):
                side_txt = f"  {hand.handedness.value} hand"
        status = ("HAND DETECTED" + side_txt) if hand_present else "NO HAND IN FRAME"
        color = (90, 230, 110) if hand_present else (80, 80, 240)
        cv2.putText(frame, status, (150, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
        if not self.model_trained:
            cv2.putText(frame, "no model yet - record & train", (12, h - 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 160, 255), 2, cv2.LINE_AA)

        for hand in result.hands:
            if np.isnan(hand.flexion):
                continue
            jc = LABEL_COLOR[hand.event.type] if hand.event is not None else (190, 190, 190)
            self._draw_hand(frame, hand.landmarks, jc)
            self._draw_meter(frame, hand)

        y = 80
        for _idx, (event, t_fired) in sorted(self._flash.items()):
            if now - t_fired > FLASH_SECONDS:
                continue
            self._banner(frame, f"{LABEL_TEXT[event.type]}  {event.confidence:.2f}",
                         LABEL_COLOR[event.type], y=y)
            y += 50

    def _banner(self, frame, text, color, y=80) -> None:
        cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3, cv2.LINE_AA)

    def _draw_hand(self, frame, landmarks, color) -> None:
        h, w = frame.shape[:2]
        px = landmarks[:, :2].copy()
        px[:, 0] *= w
        px[:, 1] *= h
        px = px.astype(int)
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, tuple(px[a]), tuple(px[b]), (70, 70, 70), 2, cv2.LINE_AA)
        for x, y in px:
            cv2.circle(frame, (int(x), int(y)), 5, color, -1, cv2.LINE_AA)

    def _draw_meter(self, frame, hand) -> None:
        h, w = frame.shape[:2]
        wx, wy = int(hand.landmarks[0, 0] * w), int(hand.landmarks[0, 1] * h)
        bx, by, bw, bh = wx - 40, wy + 25, 80, 12
        val = max(0.0, min(1.0, hand.flexion / 0.8))
        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (60, 60, 60), -1)
        cv2.rectangle(frame, (bx, by), (bx + int(bw * val), by + bh), (90, 200, 255), -1)
        cv2.putText(frame, f"curl {hand.flexion:.2f}", (bx, by - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)

    # -- accessors ------------------------------------------------------------
    def latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._jpeg

    def stats(self) -> dict:
        rate = self.hand_frames / self.frames if self.frames else 0.0
        rec = None
        if self._rec is not None:
            rec = {"label": self._rec.label,
                   "remaining": round(max(0.0, self._rec.end - time.monotonic()), 1)}
        return {
            "fps": round(self.fps, 1),
            "hand_detection_rate": round(rate, 3),
            "error": self.error,
            "model_trained": self.model_trained,
            "counts": dict(self._counts),
            "recording": rec,
            "training": self._training,
            "train_report": self._train_report,
            "train_error": self._train_error,
            "recent_events": [
                {"type": e.type.value, "hand": e.handedness.value,
                 "confidence": round(e.confidence, 2)} for e in list(self._events)[:8]
            ],
        }


PAGE = """<!doctype html><html><head><meta charset="utf-8">
<title>Hand Gesture Trainer</title><style>
 :root{color-scheme:dark}
 body{margin:0;background:#0c0c10;color:#e9e9ec;font-family:-apple-system,Segoe UI,Roboto,sans-serif;
      display:flex;flex-direction:column;align-items:center;gap:14px;padding:18px}
 h1{font-weight:600;font-size:18px;margin:2px 0}
 #view{border-radius:12px;max-width:96vw;box-shadow:0 12px 44px rgba(0,0,0,.55)}
 .row{display:flex;gap:10px;flex-wrap:wrap;justify-content:center;align-items:center}
 button{font:inherit;font-weight:600;border:0;border-radius:10px;padding:10px 16px;cursor:pointer;color:#0c0c10}
 .beckon{background:#5fe07a}.shoo{background:#5fadff}.nothing{background:#c9c9d2}
 .train{background:#ffd24a;padding:12px 22px}
 button:disabled{opacity:.45;cursor:not-allowed}
 .count{font-variant-numeric:tabular-nums;background:#1a1a20;border-radius:8px;padding:6px 10px;font-size:13px}
 #status{min-height:20px;color:#8ed6a6;font-size:13px;text-align:center}
 .hint{color:#9a9aa2;font-size:12.5px;max-width:680px;text-align:center;line-height:1.5}
 code{background:#1d1d22;padding:1px 6px;border-radius:5px}
 #rec{color:#ff8a8a;font-weight:600;min-height:18px}
</style></head><body>
 <h1>Hand Gesture Trainer — record · train · use</h1>
 <img id="view" src="/stream" alt="camera">
 <div id="rec"></div>
 <div class="row">
   <button class="beckon" onclick="rec('beckon')">● Record BECKON</button>
   <button class="shoo"   onclick="rec('shoo')">● Record SHOO</button>
   <button class="nothing" onclick="rec('nothing')">● Record NOTHING</button>
   <label class="count">clip&nbsp;<select id="secs">
     <option>1.5</option><option selected>2</option><option>2.5</option><option>3</option></select>s</label>
 </div>
 <div class="row">
   <span class="count" id="c-beckon">beckon 0</span>
   <span class="count" id="c-shoo">shoo 0</span>
   <span class="count" id="c-nothing">nothing 0</span>
   <button class="train" id="trainbtn" onclick="train()">⟳ Train model</button>
 </div>
 <div id="status">loading…</div>
 <div class="hint">Record several clips of each: <b>BECKON</b> = curl fingers in (“come here”),
   <b>SHOO</b> = push your open palm out (“go away”), <b>NOTHING</b> = hold still, rest, type,
   wave hello — anything that is <i>not</i> a gesture. Aim for ~12 beckon, ~12 shoo, ~15 nothing,
   then <b>Train</b>. More variety = better accuracy. CLI equivalent: <code>train.py</code>.</div>
<script>
 const secs = ()=>document.getElementById('secs').value;
 async function rec(label){ await fetch(`/record?label=${label}&seconds=${secs()}`,{method:'POST'}); }
 async function train(){
   document.getElementById('status').textContent = 'training…';
   const r = await (await fetch('/train',{method:'POST'})).json();
   if(!r.ok){ document.getElementById('status').textContent = 'train error: '+r.error; return; }
 }
 async function poll(){
   try{
     const s = await (await fetch('/stats')).json();
     for(const k of ['beckon','shoo','nothing'])
       document.getElementById('c-'+k).textContent = `${k} ${s.counts[k]||0}`;
     const recEl = document.getElementById('rec');
     recEl.textContent = s.recording ? `● RECORDING ${s.recording.label.toUpperCase()} — ${s.recording.remaining}s` : '';
     document.getElementById('trainbtn').disabled = s.training;
     const ev = s.recent_events[0];
     let msg;
     if(s.error){ msg = 'ERROR: '+s.error; }
     else if(s.training){ msg = 'training…'; }
     else if(s.train_error){ msg = 'train error: '+s.train_error; }
     else if(s.train_report){ const a=s.train_report.heldout_accuracy;
       msg = `model ready · ${s.train_report.n_windows} windows`+(a!=null?` · held-out ${(a*100).toFixed(0)}%`:'');
     } else { msg = s.model_trained ? 'model loaded' : 'no model yet — record samples, then Train'; }
     msg += ` · ${s.fps} fps · hand ${(s.hand_detection_rate*100).toFixed(0)}%`;
     if(ev) msg += ` · last: ${ev.type} (${ev.confidence})`;
     document.getElementById('status').textContent = msg;
   }catch(e){}
   setTimeout(poll, 400);
 }
 poll();
</script></body></html>"""


def make_handler(view: TrackerView):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, ctype, body: bytes):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/":
                self._send(200, "text/html; charset=utf-8", PAGE.encode())
            elif path == "/stats":
                self._send(200, "application/json", json.dumps(view.stats()).encode())
            elif path == "/snapshot":
                jpg = view.latest_jpeg()
                if jpg is None:
                    self.send_error(503)
                else:
                    self._send(200, "image/jpeg", jpg)
            elif path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type",
                                 "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        jpg = view.latest_jpeg()
                        if jpg is None:
                            time.sleep(0.03)
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode())
                        self.wfile.write(jpg + b"\r\n")
                        time.sleep(1 / 30)
                except (BrokenPipeError, ConnectionResetError):
                    return
            else:
                self.send_error(404)

        def do_POST(self):
            parsed = urlparse(self.path)
            q = parse_qs(parsed.query)
            if parsed.path == "/record":
                label = q.get("label", [""])[0]
                seconds = float(q.get("seconds", ["2"])[0])
                ok, msg = view.start_recording(label, seconds)
                self._send(200 if ok else 409, "application/json",
                           json.dumps({"ok": ok, "msg": msg}).encode())
            elif parsed.path == "/train":
                result = view.train()
                self._send(200, "application/json", json.dumps(result).encode())
            else:
                self.send_error(404)

    return Handler


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Browser trainer for the gesture tracker")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--port", type=int, default=8011)
    p.add_argument("--dataset", default="gestures_dataset.csv")
    p.add_argument("--model", default="hand_model.joblib")
    p.add_argument("--web-out", default=None,
                   help="website hand-model dir to export to on Train "
                        "(default: sibling portfolio site)")
    args = p.parse_args(argv)

    view = TrackerView(args.camera, args.width, args.height, args.dataset,
                       args.model, args.web_out)
    view.start()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(view))
    print(f"[server] open http://localhost:{args.port}  (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[server] stopping")
    finally:
        view.stop()
        server.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
