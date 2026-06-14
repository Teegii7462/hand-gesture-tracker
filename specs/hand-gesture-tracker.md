# Hand Gesture Tracker (Beckon / Shoo)

> **Revision 2.** After live testing, the threshold heuristic proved unreliable
> (~30% accuracy; false fires on static hands). The detector is now a **trained
> ML classifier** learned from the user's own movements, with an explicit
> `nothing` (idle) class. Tracking is now **single-hand at a time** (the most
> prominent hand), still reporting **left vs right** correctly. The heuristic
> remains only as a no-model fallback.

## Objective
A Python library that detects two dynamic hand gestures from a live webcam: a **beckon** ("come here" — fingers curling inward, reported as `TOWARD_ME`) and a **shoo** ("go away" — fingers/palm pushing outward, reported as `TOWARD_CAMERA`). Detection is performed by a small machine-learning classifier trained on the user's own recorded beckon / shoo / idle samples, so it learns how that person actually moves and rejects resting or incidental motion. It is built for developers who want a drop-in, real-time gesture signal that the end user can personalize in minutes. The library exposes a polling core with a callback layer, ships a browser-based record→train→use app, and persists the trained model locally.

## Requirements

- **R1.** Capture frames from a standard webcam and detect hand landmarks using MediaPipe (Hand Landmarker / Tasks API), tracking the **single most prominent hand** at a time. It must correctly report whether that hand is **left or right** and handle the user switching hands.
- **R2.** For each frame, compute a **handedness-normalized feature vector** from the hand landmarks (finger curls, palm orientation, fingertip geometry, depth) so a left hand and a right hand of the same gesture map to comparable features.
- **R3.** Maintain a rolling **window** of recent frames and classify the windowed motion with a trained model into one of three classes: `beckon` (→ `TOWARD_ME`), `shoo` (→ `TOWARD_CAMERA`), or `nothing` (idle / non-gesture). The model — not a fixed threshold — decides.
- **R4.** Emit exactly one `GestureEvent` per gesture: fire when the model predicts `beckon` or `shoo` above a confidence threshold, then debounce (a cooldown plus a return to `nothing`) so one motion does not fire repeatedly and a held pose does not re-fire.
- **R5.** Detection is per-hand and reports the active hand's handedness (`LEFT`/`RIGHT`) and a stable hand index; when the user switches hands, state for the new hand is tracked independently.
- **R6.** Each `GestureEvent` exposes at minimum: `type` (`TOWARD_ME` | `TOWARD_CAMERA`), `confidence` (float 0.0–1.0, the model probability), `handedness` (`LEFT` | `RIGHT`), `hand_index` (int), and `timestamp`.
- **R7.** Provide a polling core: `process_frame(frame) -> FrameResult` (and a camera-free `process_landmarks(...)`), where `FrameResult` contains, per detected hand, its landmarks and any `GestureEvent` fired on that frame.
- **R8.** Provide a callback layer: `on_gesture(callback)` registers a handler invoked once per fired `GestureEvent`.
- **R9.** Provide a **data-collection mode**: the user records labeled samples for all three classes (`beckon`, `shoo`, `nothing`) from their own movements; samples are appended to a documented dataset file.
- **R10.** Provide a **training step** that reads the collected dataset, builds windowed training examples, trains the classifier, reports held-out accuracy, and saves the model to a local file. A previously saved model is loaded on startup if present.
- **R11.** Ship a runnable **browser app** that shows the live camera with the hand skeleton overlaid and a flashing `TOWARD ME` / `TOWARD CAMERA` label, and lets the user **record samples, train, and immediately use the new model** without leaving the page. Gesture events are also logged to the console.
- **R12.** Run in real time on a typical laptop CPU: sustained **≥15 FPS** end-to-end, with gesture-fire latency under **~200 ms**. Model inference per frame must be a small fraction of the frame budget.

## Constraints

- **C1.** Python 3.10+, using MediaPipe, OpenCV, NumPy, and scikit-learn. CPU-only; no GPU required.
- **C2.** Input is a single ordinary webcam at standard resolution. No depth camera or special hardware.
- **C3.** Dataset, trained model, and any calibration file are stored as local files (CSV dataset, joblib/pickle model). The browser app binds to `localhost` only; no external network.
- **C4.** The classifier is a lightweight classical model (e.g. random forest / gradient boosting on windowed features), not a deep net — it must train in seconds on a few minutes of one user's data. Deep-learning backends (PyTorch/TF) are out of scope.
- **C5.** (Out of scope) Any gesture other than beckon/shoo/idle — including hello waves, swipes, pinches, sign language — plus full-body/pose tracking and multi-person scenes. Tracking two hands *simultaneously* is explicitly out of scope (single hand at a time).
- **C6.** (Out of scope) PyPI packaging and mobile/native ports.

## Edge Cases

- **E1.** No hand in frame → no events; `FrameResult` has an empty hand list. No crash.
- **E2.** Hand present but held still / resting → classified `nothing`; no event fired. (This is the primary failure of the old heuristic and is now covered by the trained idle class.)
- **E3.** A weak / ambiguous motion whose top class probability is below the confidence threshold → no event.
- **E4.** Same gesture repeated faster than the cooldown → one event per cooldown window; a sustained pose does not re-fire until the model returns to `nothing`.
- **E5.** The hand leaves and re-enters, or the user switches hands → per-hand window/state resets; no spurious event on re-entry.
- **E6.** Both hands raised at once → only the single most prominent hand is tracked (per R1); the other is ignored that frame.
- **E7.** No trained model found on startup → fall back to the heuristic detector (or clearly report "no model; please train"); the app still runs.
- **E8.** Low light / partial hand / low MediaPipe confidence → that frame contributes no usable features; no event.
- **E9.** A side-to-side "hello" wave → classified `nothing` (true negative), provided such motion is represented in the idle training data.
- **E10.** Hand at the frame edge or partially out of view → handled gracefully; never crashes.

## Definition of Done

- [ ] **D1.** Opening the browser app shows the live camera with the hand skeleton overlaid on the tracked hand in real time, and a status indicator for whether a hand is detected and which hand (L/R). (verifies R1, R11)
- [ ] **D2.** After training on the user's samples, a beckon fires `TOWARD_ME` and a shoo fires `TOWARD_CAMERA`, with the correct flashing label and a matching console event including confidence and handedness. (verifies R3, R4, R6, R8, R11)
- [ ] **D3.** A single gesture fires exactly once; holding the pose or repeating within the cooldown does not spam events. (verifies R4, E4)
- [ ] **D4.** `process_frame()` returns a `FrameResult`; a handler registered via `on_gesture(...)` is invoked once per event. (verifies R7, R8)
- [ ] **D5.** Detection works for both the left and the right hand (used one at a time), with the correct handedness reported on each event. (verifies R1, R5)
- [ ] **D6.** Recording samples then clicking **Train** in the browser produces a model with a reported held-out accuracy, and the app immediately uses it; on a realistic recorded session the trained model substantially outperforms the old heuristic. (verifies R9, R10)
- [ ] **D7.** Data-collection writes labeled `beckon` / `shoo` / `nothing` samples to the documented dataset file, and training consumes them. (verifies R9, R10)
- [ ] **D8.** A still/resting hand and an idle/fidgeting hand produce **zero** false gesture events with a trained model that includes idle data. (verifies E2, E3, E9)
- [ ] **D9.** The end-to-end loop sustains ≥15 FPS with sub-~200 ms fire latency; per-frame model inference is a small fraction of the budget. (verifies R12)
- [ ] **D10.** No-hand, hand-exit/switch, and no-model cases all run without crashing and behave as specified. (verifies E1, E5, E6, E7, E10)
