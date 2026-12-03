"""Subject-centred constrained similarity alignment.

A stays fixed (optionally pushed in by Z_A about its subject); B is mapped by its
cover-fit base transform and then R (canvas -> canvas) so that B's subject centroid
lands on A's and its robust size (sqrt of area) matches, within bounds:

* B is never shrunk below cover (no black borders); if B's subject is *larger*, A is
  pushed in instead (<= max_push_in), ramped smoothly during pure A.
* translation is clamped so B's frame always covers the canvas;
* rotation only for elongated subjects with reliable principal axes (off by default:
  round subjects have unstable axes).

Whatever residual offset/scale remains is absorbed by the morph itself.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import geometry as G


@dataclass
class SubjectStats:
    centroid: tuple[float, float]
    area: float
    size: float                 # sqrt(area)
    angle: float                # principal axis angle (rad)
    elongation: float           # sqrt(lambda1/lambda2)

    def to_dict(self):
        return {"centroid": list(self.centroid), "area": self.area, "size": self.size,
                "angle_deg": math.degrees(self.angle), "elongation": self.elongation}


def subject_stats(m: np.ndarray, thr: float = 0.5, main_only: bool = True) -> SubjectStats | None:
    """Stats of the subject's MAIN component (holes filled; the region the correspondence and
    mesh use), or of the whole mask (``main_only=False``, used by the rigid fallback)."""
    from .masks import main_component

    if main_only:
        filled, st = main_component(m, thr)
        if st["area"] == 0:
            return None
    else:
        filled = m > thr
    ys, xs = np.nonzero(filled)
    if len(xs) < 16:
        return None
    cx, cy = float(xs.mean()), float(ys.mean())
    C = np.cov(np.stack([xs - cx, ys - cy]))
    ev, evec = np.linalg.eigh(C)
    ev = np.maximum(ev, 1e-9)
    ang = float(math.atan2(evec[1, 1], evec[0, 1]))
    return SubjectStats((cx, cy), float(len(xs)), float(math.sqrt(len(xs))), ang, float(math.sqrt(ev[1] / ev[0])))


@dataclass
class Alignment:
    R: np.ndarray                       # B canvas -> canvas at the overlap
    Z_a: np.ndarray                     # A push (canvas -> canvas), identity if none
    push_a: float
    scale_b: float
    rot_deg: float
    desired_scale: float
    residual_offset_px: float           # centroid distance left for the morph
    residual_log_scale: float
    notes: list[str] = field(default_factory=list)

    def to_dict(self):
        return {"R_b": np.asarray(self.R).tolist(), "Z_a": np.asarray(self.Z_a).tolist(), "push_a": self.push_a,
                "scale_b": self.scale_b, "rot_deg": self.rot_deg, "desired_scale_b_over_a": self.desired_scale,
                "residual_offset_px": self.residual_offset_px, "residual_log_scale": self.residual_log_scale,
                "notes": self.notes}


def _clamp_translation(s, theta, t, b_dom, canvas_wh):
    """Clamp the translation of x -> s*Rot(theta)*x + t so that the B source domain
    (b_dom: base-mapped source corners in canvas coords) still covers the canvas."""
    W, H = canvas_wh

    def M(tt):
        return G.similarity(math.log(s), theta, tt[0], tt[1])

    def covered(tt):
        Minv = G.invert(M(tt))
        C = np.array([[0, 0], [W - 1, 0], [0, H - 1], [W - 1, H - 1]], float)
        Q = G.apply(Minv, C)
        # inside the convex quad b_dom?
        return all(_inside_quad(q, b_dom) for q in Q)

    if abs(theta) < 1e-9:
        x0, y0 = b_dom[:, 0].min(), b_dom[:, 1].min()
        x1, y1 = b_dom[:, 0].max(), b_dom[:, 1].max()
        lo_x, hi_x = (W - 0.5) - s * (x1 + 0.0), -0.5 - s * x0
        lo_y, hi_y = (H - 0.5) - s * y1, -0.5 - s * y0
        tx = float(np.clip(t[0], min(lo_x, hi_x), max(lo_x, hi_x))) if lo_x <= hi_x else float((lo_x + hi_x) / 2)
        ty = float(np.clip(t[1], min(lo_y, hi_y), max(lo_y, hi_y))) if lo_y <= hi_y else float((lo_y + hi_y) / 2)
        return np.array([tx, ty]), lo_x <= hi_x and lo_y <= hi_y
    # rotated: shrink the translation toward the centred solution by bisection
    t0 = np.array([(W - 1) / 2.0, (H - 1) / 2.0]) - G.apply(G.similarity(math.log(s), theta), [b_dom.mean(0)])[0]
    if covered(t):
        return np.asarray(t, float), True
    if not covered(t0):
        return t0, False
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if covered(t0 + mid * (np.asarray(t) - t0)):
            lo = mid
        else:
            hi = mid
    return t0 + lo * (np.asarray(t) - t0), True


def _inside_quad(q, quad, tol=1e-6):
    # quad corners ordered (tl, tr, br, bl)
    sgn = []
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        sgn.append((b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0]))
    sgn = np.asarray(sgn)
    return bool((sgn >= -tol * 1e3).all() or (sgn <= tol * 1e3).all())


def source_domain(base: np.ndarray, src_wh) -> np.ndarray:
    w, h = src_wh
    C = np.array([[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]], float)
    return G.apply(base, C)


def align_subjects(sa: SubjectStats, sb: SubjectStats, canvas_wh, b_dom: np.ndarray, edit) -> Alignment:
    """``sa``/``sb``: subject stats in canvas coordinates (A after its base map, B after its base map)."""
    W, H = canvas_wh
    notes = []
    desired = sa.size / sb.size                       # zoom B needs (B canvas units -> A canvas units)
    if desired >= 1.0:
        push = 1.0
        s = min(desired, edit.max_scale)
        if desired > edit.max_scale + 1e-9:
            notes.append(f"B would need x{desired:.2f} zoom; clamped to max_scale={edit.max_scale} (morph absorbs the rest)")
    else:
        push = min(1.0 / desired, edit.max_push_in)
        s = max(1.0, desired * push)
        if 1.0 / desired > edit.max_push_in + 1e-9:
            notes.append(f"A would need x{1 / desired:.2f}; clamped to max_push_in={edit.max_push_in}")
    pa = np.asarray(sa.centroid)
    theta0 = 0.0
    if edit.rotation_align and sa.elongation > 1.5 and sb.elongation > 1.5:
        d = (sa.angle - sb.angle + math.pi / 2) % math.pi - math.pi / 2   # axes are sign-free
        if abs(math.degrees(d)) <= edit.max_rot_deg:
            theta0 = d
        else:
            notes.append(f"principal-axis rotation {math.degrees(d):.1f} deg exceeds max_rot_deg; not rotated")

    def solve_pair(s, push, theta):
        """B scale s, A push -> (R, Z, residual px, theta used, notes). A is zoomed about a pivot that
        moves its subject toward where B's subject can go (any pivot inside the canvas keeps A
        covering the frame); B's translation is clamped so B always covers the frame."""
        loc = []
        Z = G.similarity_about(tuple(pa), math.log(push)) if push > 1 + 1e-9 else G.identity()
        target = G.apply(Z, [pa])[0]

        def solve(s_, th_):
            t_ = target - G.apply(G.similarity(math.log(s_), th_), [sb.centroid])[0]
            return _clamp_translation(s_, th_, t_, b_dom, canvas_wh)

        t2, ok = solve(s, theta)
        if not ok and abs(theta) > 0:
            lo, hi = s, edit.max_scale
            if hi > lo and solve(hi, theta)[1]:
                for _ in range(30):
                    mid = 0.5 * (lo + hi)
                    if solve(mid, theta)[1]:
                        hi = mid
                    else:
                        lo = mid
                loc.append(f"rotation needs cover zoom: B scale raised {s:.3f} -> {hi:.3f}")
                s = hi
            else:
                loc.append(f"rotation {math.degrees(theta):.1f} deg cannot cover the frame within max_scale; not rotated")
                theta = 0.0
            t2, ok = solve(s, theta)
        if push > 1 + 1e-9:
            for _ in range(3):
                pb_ = G.apply(G.similarity(math.log(s), theta, float(t2[0]), float(t2[1])), [sb.centroid])[0]
                piv = (pb_ - push * pa) / (1.0 - push)
                piv = np.array([np.clip(piv[0], 0, W - 1), np.clip(piv[1], 0, H - 1)])
                Z = G.similarity_about(tuple(piv), math.log(push))
                target = G.apply(Z, [pa])[0]
                t2, ok = solve(s, theta)
        if not ok:
            loc.append("B cannot cover the canvas at this scale; centred instead")
        R = G.similarity(math.log(s), theta, float(t2[0]), float(t2[1]))
        res = float(np.linalg.norm(G.apply(R, [sb.centroid])[0] - target))
        return R, Z, res, theta, s, loc

    # small joint search: extra common zoom of A and B buys translation room (B at scale 1 cannot move);
    # trade residual offset against size mismatch and crop
    diag = math.hypot(W, H)
    best = None
    for f in np.linspace(1.0, 1.3, 7):
        s_c = min(edit.max_scale, s * f)
        p_c = min(edit.max_push_in, push * f) if push > 1 + 1e-9 or desired < 1 else 1.0
        if desired < 1:
            p_c = min(edit.max_push_in, max(push, s_c / desired))
        R_c, Z_c, res_c, th_c, s_used, loc = solve_pair(s_c, p_c, theta0)
        size_err = abs(math.log(desired * p_c / s_used))
        score = 2.0 * res_c / diag + 0.6 * size_err + 0.2 * (math.log(s_used) + math.log(p_c))
        if best is None or score < best[0] - 1e-9:
            best = (score, R_c, Z_c, res_c, th_c, s_used, p_c, loc)
    _, R, Z, res, theta, s, push, loc = best
    notes += loc
    if desired < 1:
        notes.append(f"B's subject is larger: A pushed in x{push:.3f} (about a pivot toward B's subject) instead of "
                     f"shrinking B")
    pb = G.apply(R, [sb.centroid])[0]
    target = pb  # residual reported below
    return Alignment(R=R, Z_a=Z, push_a=float(push), scale_b=float(s), rot_deg=math.degrees(theta),
                     desired_scale=float(desired), residual_offset_px=res,
                     residual_log_scale=float(math.log(desired * push / s)), notes=notes)
