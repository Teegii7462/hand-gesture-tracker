# Hand Gesture Tracker — Beckon / Shoo (trained)

Real-time detection of two hand gestures from a webcam, using a **classifier you
train on your own hand**:

| Gesture | Motion | Event |
|---------|--------|-------|
| **Beckon** | fingers curl inward, "come here" | `GestureType.TOWARD_ME` |
| **Shoo**   | open palm pushes outward, "go away" | `GestureType.TOWARD_CAMERA` |
| *(Nothing)* | resting / fidgeting / hello wave | *no event* |

Built on MediaPipe Hand Landmarker (Tasks API) + a scikit-learn model. Tracks
**one hand at a time** but reports **left vs right** correctly. The earlier
threshold heuristic was unreliable (false fires on still hands); detection is now
**learned from your recorded samples**, with an explicit `nothing` class so a
resting hand stays quiet. Spec: [`specs/hand-gesture-tracker.md`](specs/hand-gesture-tracker.md).

## Setup

```bash
./setup.sh        # venv + deps (incl. scikit-learn) + model file + tests
```

## Train it on your hand (recommended: the browser app)

```bash
./.venv/bin/python webcam_server.py      # then open http://localhost:8011
```

In the page:
1. **Record** several clips of each class with the buttons:
   - **Beckon** — curl your fingers in, "come here" (record ~12 clips)
   - **Shoo** — push your open palm out, "go away" (~12 clips)
   - **Nothing** — hold still, rest, type, wave hello — anything that is *not* a
     gesture (~15 clips). This is what stops a resting hand from triggering.
2. Click **Train model** — it trains in a few seconds and loads live immediately,
   showing held-out accuracy.
3. Beckon / shoo at the camera and watch **TOWARD ME** / **TOWARD CAMERA** flash.

More variety in your samples = better accuracy. Keep your whole hand in frame,
~40–80 cm from the camera, well lit.

## Use it on the website (auto-exported on every train)

The sibling **Hallway portfolio** site (`../Nandia Egch`) runs this model in the
browser — beckon/shoo navigate the 3D hallway. It can't load a `.joblib`, so every
train **re-exports a JSON bundle** the site evaluates with a faithful TypeScript
port of [`features.py`](gesture_tracker/features.py):

- The browser trainer's **Train** button and `train.py` both call
  [`export_web.py`](export_web.py) automatically. No extra step — train, and the
  website is updated.
- It writes `gesture-model.json` to the site's `public/hand-model/` and golden
  test fixtures (real windows + the features/probabilities this model computed) to
  the site's `src/lib/gesture/__fixtures__/`. The website's `npm test` replays
  those windows through its port and asserts a ~1e-6 match, so the two never drift.

```bash
./.venv/bin/python export_web.py                 # manual re-export (defaults to ../Nandia Egch)
./.venv/bin/python train.py --no-web-export      # train without touching the website
./.venv/bin/python export_web.py --out /path/to/site/public/hand-model
```

If the projects aren't checked out side by side, pass `--out`.

### Or train from the command line

```bash
./.venv/bin/python demo.py --record beckon  --samples 15
./.venv/bin/python demo.py --record shoo    --samples 15
./.venv/bin/python demo.py --record nothing --samples 15
./.venv/bin/python train.py                 # -> hand_model.joblib (+ held-out accuracy)
./.venv/bin/python demo.py                  # live detection with the trained model
```

## Library usage

```python
from gesture_tracker import GestureTracker, GestureModel, HandObservation, HandSide

model = GestureModel.load("hand_model.joblib")
tracker = GestureTracker(max_hands=1, model=model)

@tracker.on_gesture
def on_gesture(event):
    print(event.type.value, event.handedness.value, round(event.confidence, 2))

# camera-free core (feed extracted landmarks):
result = tracker.process_landmarks(timestamp, [HandObservation(HandSide.RIGHT, landmarks_21x3)])
# or from a raw BGR frame (needs MediaPipe):
result = tracker.process_frame(frame)
```

Train programmatically:

```python
from gesture_tracker import train_from_dataset
model, report = train_from_dataset("gestures_dataset.csv")
print(report["heldout_accuracy"])
model.save("hand_model.joblib")
```

## How it works

1. **Landmarks** — MediaPipe Hand Landmarker gives 21 points for the most
   prominent hand.
2. **Features** ([`features.py`](gesture_tracker/features.py)) — each frame becomes a
   translation/scale/**handedness**-invariant pose vector (finger curls, palm
   orientation, fingertip geometry). A left hand is mirrored to one chirality, so
   one model serves both hands.
3. **Windowing** — a rolling ~0.5 s window is summarized by mean / **std** / net
   change / peak velocity per feature, plus wrist motion (the toward/away depth
   signal). The std terms make a still hand obviously `nothing`.
4. **Model** ([`model.py`](gesture_tracker/model.py)) — a random forest classifies
   each window as `beckon` / `shoo` / `nothing`.
5. **Debounce** ([`ml_detector.py`](gesture_tracker/ml_detector.py)) — fires once when
   the model is confident for a couple of consecutive windows, then requires a
   return to `nothing` before firing again.

```
gesture_tracker/
  events.py · config.py · landmarks.py
  features.py · model.py · ml_detector.py · training.py   # the ML pipeline
  detector.py        # heuristic fallback (used only when no model is trained)
  tracker.py         # GestureTracker: single hand, polling + callbacks, model-aware
  calibration.py · dataset.py · camera.py
webcam_server.py     # browser app: record -> train -> use
demo.py              # live / --record / --calibrate (CLI)
train.py             # train a model from a recorded dataset
tests/               # 74 tests, camera-free (synthetic landmarks)
```

## Testing

```bash
./.venv/bin/python -m pytest -q
```

The suite drives the whole pipeline with **synthetic hand landmarks** (a geometric
21-point hand whose fingers curl by a controllable amount). The ML tests record
synthetic beckon/shoo/nothing clips, train a model, and assert >90% held-out
accuracy, correct real-time detection for **both hands**, and **zero false fires on
idle/static clips** — the regression that motivated the ML switch.

### What still needs your webcam
- **D1/D2 visual:** the live skeleton overlay and flashing labels.
- **D6 train-and-use:** record your own samples, Train, and confirm beckon/shoo
  fire correctly. Real-world accuracy depends on the variety/quality of what you
  record — a few minutes of good samples per class goes a long way.
- **D9 full FPS:** the browser app shows live FPS (≥15 expected; the camera caps
  it near 30 on this machine).
```
