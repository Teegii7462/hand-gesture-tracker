"""Synthetic labeled gesture clips for testing the ML pipeline.

Generates short landmark sequences for beckon / shoo / nothing with per-clip
randomization (amplitude, speed, position, hand) plus landmark noise, so trained
models are exercised on variety rather than one fixed trajectory.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from gesture_tracker.events import HandSide
from .synthetic import make_hand

NOISE = 0.012


def _ramp(a, b, n):
    return list(np.linspace(a, b, n))


def _seq(curls, rng, depths=None, wx=0.5, side=HandSide.RIGHT, noise=NOISE):
    out = []
    for i, c in enumerate(curls):
        d = 0.0 if depths is None else depths[i]
        hand = make_hand(c, wrist=(wx, 0.6, d), handedness=side)
        out.append(hand + rng.normal(0, noise, (21, 3)))
    return np.array(out)


def gesture_clip(kind: str, side: HandSide, rng: np.random.Generator) -> np.ndarray:
    """Return a ``(T, 21, 3)`` landmark clip for the given gesture kind."""
    if kind == "beckon":
        base = rng.uniform(0.1, 0.2)
        amp = rng.uniform(0.45, 0.65)
        n = int(rng.integers(8, 12))
        curls = (_ramp(base, base + amp, n) + _ramp(base + amp, base, n)) * 2
        return _seq(curls, rng, wx=rng.uniform(0.4, 0.6), side=side)
    if kind == "shoo":
        base = rng.uniform(0.45, 0.6)
        amp = rng.uniform(0.35, 0.55)
        dep = rng.uniform(0.18, 0.32)
        n = int(rng.integers(8, 12))
        curls = (_ramp(base, base - amp, n) + _ramp(base - amp, base, n)) * 2
        depths = (_ramp(0, -dep, n) + _ramp(-dep, 0, n)) * 2
        return _seq(curls, rng, depths=depths, wx=rng.uniform(0.4, 0.6), side=side)
    # nothing: static / drift / hello-wave / fidget
    mode = int(rng.integers(0, 4))
    n = int(rng.integers(30, 50))
    if mode == 0:
        return _seq([rng.uniform(0.1, 0.6)] * n, rng)
    if mode == 1:
        return _seq([rng.uniform(0.25, 0.35) for _ in range(n)], rng)
    if mode == 2:  # hello wave: lateral motion, constant curl
        c = rng.uniform(0.2, 0.4)
        out = []
        for i in range(n):
            x = 0.5 + 0.2 * np.sin(i * 0.4)
            out.append(make_hand(c, wrist=(x, 0.6, 0.0)) + rng.normal(0, NOISE, (21, 3)))
        return np.array(out)
    return _seq([0.3 + 0.05 * np.sin(i * 0.5) + rng.normal(0, 0.02) for i in range(n)], rng)


def training_samples(rng: np.random.Generator,
                     n_each: int = 25, n_nothing: int = 40) -> List[Dict]:
    """Build a list of dataset-style sample dicts for both hands."""
    samples: List[Dict] = []
    for _ in range(n_each):
        for side in (HandSide.RIGHT, HandSide.LEFT):
            samples.append({"label": "beckon", "handedness": side.value,
                            "landmarks": gesture_clip("beckon", side, rng)})
            samples.append({"label": "shoo", "handedness": side.value,
                            "landmarks": gesture_clip("shoo", side, rng)})
    for _ in range(n_nothing):
        samples.append({"label": "nothing", "handedness": "RIGHT",
                        "landmarks": gesture_clip("nothing", HandSide.RIGHT, rng)})
    return samples
