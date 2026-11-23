"""Synthetic fixtures (no copyrighted footage in tests, spec §6).

World A: dark-grey textured background, a bright disc ("cup rim") at a known place.
World B: different colours; frames 0-19 and 41-.. show only a distractor square,
frames 20-40 show a disc at a *different* position and size. The best match cut is
therefore A's end -> B's disc segment, and the alignment must move/scale B's disc
onto A's disc.
"""
from __future__ import annotations

import os

import cv2
import numpy as np
import pytest

os.environ.setdefault("MATCHCUT_NO_MODELS", "1")

from matchcut_edit import media  # noqa: E402

FPS = 24
A_DISC = (0.38, 0.46, 0.20)  # cx, cy (normalised), radius (fraction of height)
B_DISC = (0.47, 0.42, 0.17)


def _bg(h, w, base, seed):
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 6, (h // 8 + 1, w // 8 + 1, 3))
    noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip(np.array(base, np.float32)[None, None] + noise, 0, 255)


def make_video(path, frames, fps=FPS):
    h, w = frames[0].shape[:2]
    with media.VideoWriter(str(path), (w, h), fps, crf=12, preset="ultrafast") as wr:
        for f in frames:
            wr.write(f.astype(np.uint8))
    return str(path)


def scene_a(n=48, size=(320, 180), letterbox=0, drift=0.0):
    w, h = size
    out = []
    for k in range(n):
        f = _bg(h, w, (60, 60, 70), 1)
        cx, cy, r = A_DISC
        cv2.circle(f, (int((cx + drift * k / n) * w), int(cy * h)), int(r * h), (235, 230, 220), -1, cv2.LINE_AA)
        cv2.line(f, (0, int(0.85 * h)), (w, int(0.85 * h)), (150, 150, 150), 2)
        if letterbox:
            f[:letterbox] = 0
            f[-letterbox:] = 0
        out.append(f)
    return out


def scene_b(n=72, size=(320, 180), disc_frames=range(20, 41)):
    w, h = size
    out = []
    for k in range(n):
        f = _bg(h, w, (30, 70, 120), 2)
        if k in disc_frames:
            cx, cy, r = B_DISC
            cv2.circle(f, (int(cx * w), int(cy * h)), int(r * h), (250, 240, 120), -1, cv2.LINE_AA)
        else:
            cv2.rectangle(f, (int(0.1 * w), int(0.6 * h)), (int(0.3 * w), int(0.95 * h)), (200, 90, 60), -1)
        out.append(f)
    return out


@pytest.fixture(scope="session")
def synth(tmp_path_factory):
    d = tmp_path_factory.mktemp("synth")
    paths = {
        "a": make_video(d / "a.mp4", scene_a()),
        "b": make_video(d / "b.mp4", scene_b()),
        "a_letterbox": make_video(d / "a_lb.mp4", scene_a(size=(320, 240), letterbox=36)),
        "b_portrait": make_video(d / "b_portrait.mp4", scene_b(size=(180, 320))),
        "b_30fps": make_video(d / "b30.mp4", scene_b(n=90, disc_frames=range(25, 51)), fps=30),
        "short": make_video(d / "short.mp4", scene_b(n=6)),
    }
    paths["dir"] = str(d)
    return paths


WHEEL_A = (0.42, 0.53, 0.45)  # cx, cy (normalised), radius (fraction of height)
WHEEL_B = (0.56, 0.45, 0.30)


def scene_wheel(wheel, n=48, size=(640, 360), bg=(40, 90, 110), seed=3, spokes=16, spin=0.02):
    """A spoked wheel (rim + hub + spokes) on a textured background; it slowly rotates."""
    w, h = size
    cx, cy, r = wheel[0] * w, wheel[1] * h, wheel[2] * h
    out = []
    for k in range(n):
        f = _bg(h, w, bg, seed)
        cv2.circle(f, (int(cx), int(cy)), int(r), (225, 225, 225), max(2, int(0.025 * r)), cv2.LINE_AA)
        cv2.circle(f, (int(cx), int(cy)), int(0.9 * r), (180, 180, 180), 2, cv2.LINE_AA)
        for sidx in range(spokes):
            a = 2 * np.pi * sidx / spokes + spin * k
            cv2.line(f, (int(cx), int(cy)), (int(cx + 0.9 * r * np.cos(a)), int(cy + 0.9 * r * np.sin(a))),
                     (200, 200, 200), 2, cv2.LINE_AA)
        cv2.circle(f, (int(cx), int(cy)), max(3, int(0.08 * r)), (240, 240, 240), -1, cv2.LINE_AA)
        out.append(f)
    return out


@pytest.fixture(scope="session")
def wheels(tmp_path_factory):
    d = tmp_path_factory.mktemp("wheels")
    return {"a": make_video(d / "wheel_a.mp4", scene_wheel(WHEEL_A, seed=3)),
            "b": make_video(d / "wheel_b.mp4", scene_wheel(WHEEL_B, bg=(120, 80, 50), seed=4))}
