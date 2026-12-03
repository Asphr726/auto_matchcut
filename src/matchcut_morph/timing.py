"""Overlap timeline.

N = max(2, round(D*fps)+1) transition frames, u_k = k/(N-1).
With r = overlap_anchor_fraction and integer frame indices at the work fps:

    iA(k) = aA + round(rate_a * (k - round(r*(N-1))))
    iB(k) = aB + round(rate_b * (k - round(r*(N-1))))

Both anchors occur at the same normalised time r. The default r = 1 (A is cut from
its last frame, which is its anchor) puts both anchors on the last morph frame, so
both clips move in sync for the whole overlap. Pure A ends at iA(0)-1, pure B starts
at iB(N-1)+1: no endpoint frame is shown twice and nothing freezes. By default the pure
segments are the whole clips: A from its first frame, B up to its last frame.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np


@dataclass
class OverlapTimeline:
    fps: float
    n: int                       # transition frames
    u: list[float]
    a_idx: list[int]             # A source frame per transition frame
    b_idx: list[int]
    anchor_a: int
    anchor_b: int
    pure_a: list[int]            # A frames before the overlap
    pure_b: list[int]            # B frames after the overlap
    r: float
    requested_n: int
    shortened: bool = False
    fallback: str | None = None  # 'aligned_hard_cut' when no usable overlap remains
    warnings: list[str] = field(default_factory=list)

    @property
    def duration_s(self) -> float:
        return (self.n - 1) / self.fps

    @property
    def total_frames(self) -> int:
        return len(self.pure_a) + self.n + len(self.pure_b)

    def to_dict(self):
        d = asdict(self)
        d["duration_s"] = self.duration_s
        d["a_times_s"] = [i / self.fps for i in self.a_idx]
        d["b_times_s"] = [i / self.fps for i in self.b_idx]
        d["total_frames"] = self.total_frames
        return d


def _indices(anchor, n, r, rate):
    """Integer frame indices; the anchor offset is rounded ONCE (half-up), so with rate 1 the
    indices are consecutive for any r (np.round's half-to-even would repeat frames)."""
    k = np.arange(n)
    off = int(np.floor(r * (n - 1) + 0.5))
    return (anchor + np.floor(rate * (k - off) + 0.5)).astype(int)


def build_overlap_timeline(fps: float, n_a: int, n_b: int, anchor_a: int, anchor_b: int, edit,
                           shot_a: tuple[int, int] | None = None, shot_b: tuple[int, int] | None = None
                           ) -> OverlapTimeline:
    """``shot_*`` are the [start, end) ranges of the shots containing each anchor."""
    sa = shot_a or (0, n_a)
    sb = shot_b or (0, n_b)
    r = float(edit.overlap_anchor_fraction)
    req = max(2, int(round(edit.morph_duration_s * fps)) + 1)
    min_n = max(2, int(round(edit.min_overlap_s * fps)) + 1)
    warnings = []
    n = req
    while n >= 2:
        ia = _indices(anchor_a, n, r, edit.rate_a)
        ib = _indices(anchor_b, n, r, edit.rate_b)
        if ia[0] >= sa[0] and ia[-1] < sa[1] and ib[0] >= sb[0] and ib[-1] < sb[1]:
            break
        n -= 1
    fallback = None
    if n < min_n:
        warnings.append(f"insufficient shot-safe handles for a morph (need >= {min_n} frames around both anchors, "
                        f"have {max(n, 0)}): aligned hard cut")
        fallback = "aligned_hard_cut"
        n = max(n, 2)
        ia = _indices(anchor_a, n, r, edit.rate_a)
        ib = _indices(anchor_b, n, r, edit.rate_b)
        ia = np.clip(ia, sa[0], sa[1] - 1)
        ib = np.clip(ib, sb[0], sb[1] - 1)
    elif n < req:
        warnings.append(f"overlap shortened from {req} to {n} frames ({(n - 1) / fps:.2f}s) to stay inside the shots")
    dup = int((np.diff(ia) == 0).sum() + (np.diff(ib) == 0).sum())
    if dup:
        warnings.append(f"overlap repeats {dup} source frame(s) (playback-rate adjustment, nearest-frame sampling)")
    # pure segments: a requested length stays inside the anchor's shot; None = the whole clip
    # (A from its first frame, B to its last frame, across any shot boundaries)
    if edit.pre_a_s is None:
        pure_a = list(range(0, int(ia[0])))
    else:
        pre = int(round(edit.pre_a_s * fps))
        pure_a = list(range(max(sa[0], int(ia[0]) - pre), int(ia[0])))
        if len(pure_a) < pre:
            warnings.append(f"pure A shortened to {len(pure_a) / fps:.2f}s (requested {edit.pre_a_s}s): not enough footage")
    if edit.post_b_s is None:
        pure_b = list(range(int(ib[-1]) + 1, n_b))
    else:
        post = int(round(edit.post_b_s * fps))
        pure_b = list(range(int(ib[-1]) + 1, min(sb[1], int(ib[-1]) + 1 + post)))
        if len(pure_b) < post:
            warnings.append(f"pure B shortened to {len(pure_b) / fps:.2f}s (requested {edit.post_b_s}s): not enough footage")
    u = (np.arange(n) / (n - 1)).tolist()
    return OverlapTimeline(fps=fps, n=n, u=u, a_idx=ia.tolist(), b_idx=ib.tolist(), anchor_a=anchor_a,
                           anchor_b=anchor_b, pure_a=pure_a, pure_b=pure_b, r=r, requested_n=req,
                           shortened=n < req, fallback=fallback, warnings=warnings)
