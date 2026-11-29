"""Green phone-screen tracking and antialiased screen mattes.

The matte is *geometric* (a tracked quad with rounded corners), not a chroma key: the
phone shows dark diagonal stripes and a yellowish reflection patch that a key would
punch holes into. The key is only used to locate the screen's four edges.
"""
from __future__ import annotations

import cv2
import numpy as np

# corner order everywhere: TL, TR, BR, BL (clockwise in image coords)


def green_key(rgb: np.ndarray, hsv_lo=(35, 40, 40), hsv_hi=(90, 255, 255), dominance: int = 12) -> np.ndarray:
    """Permissive green key -> uint8 {0,255}."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    k = cv2.inRange(hsv, np.array(hsv_lo, np.uint8), np.array(hsv_hi, np.uint8))
    r, g, b = (rgb[..., i].astype(np.int16) for i in range(3))
    dom = ((g - np.maximum(r, b)) > dominance).astype(np.uint8) * 255
    return cv2.bitwise_and(k, dom)


def _fill_holes(m: np.ndarray) -> np.ndarray:
    h, w = m.shape
    ff = m.copy()
    mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, mask, (0, 0), 255)
    return m | cv2.bitwise_not(ff)


def screen_blob(rgb: np.ndarray, prev_quad: np.ndarray | None = None, **key_kw) -> np.ndarray:
    k = green_key(rgb, **key_kw)
    k = cv2.morphologyEx(k, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    k = cv2.morphologyEx(k, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    pad = cv2.copyMakeBorder(k, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    k = _fill_holes(pad)[1:-1, 1:-1]
    n, lab, stats, cent = cv2.connectedComponentsWithStats(k, 8)
    if n <= 1:
        raise RuntimeError("no green screen found")
    if prev_quad is not None:
        c = prev_quad.mean(0)
        score = [stats[i, cv2.CC_STAT_AREA] / (1 + 0.01 * np.hypot(*(cent[i] - c))) if i else -1 for i in range(n)]
    else:
        score = [stats[i, cv2.CC_STAT_AREA] if i else -1 for i in range(n)]
    return (lab == int(np.argmax(score))).astype(np.uint8) * 255


def _line_intersect(l1, l2):
    (vx1, vy1, x1, y1), (vx2, vy2, x2, y2) = l1, l2
    A = np.array([[vx1, -vx2], [vy1, -vy2]], np.float64)
    t = np.linalg.solve(A, np.array([x2 - x1, y2 - y1], np.float64))
    return np.array([x1 + t[0] * vx1, y1 + t[0] * vy1])


def order_corners(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, np.float64).reshape(4, 2)
    c = pts.mean(0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]  # from -pi: TL, TR, BR, BL for a roughly axis-aligned quad
    s = pts.sum(1)
    k = int(np.argmin(s))
    return np.roll(pts, -k, axis=0)


def fit_quad(blob: np.ndarray, corner_trim: float = 0.18) -> np.ndarray:
    """Sub-pixel 4-corner fit: rough polygon from the hull, then one fitLine per edge
    on boundary points away from the (rounded) corners, then line intersections."""
    cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(cnt)
    peri = cv2.arcLength(hull, True)
    rough = None
    for eps in np.linspace(0.01, 0.1, 40):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) == 4:
            rough = ap.reshape(4, 2).astype(np.float64)
            break
    if rough is None:
        rect = cv2.minAreaRect(cnt)
        rough = cv2.boxPoints(rect).astype(np.float64)
    rough = order_corners(rough)
    P = cnt.reshape(-1, 2).astype(np.float64)
    lines = []
    for i in range(4):
        a, b = rough[i], rough[(i + 1) % 4]
        d = b - a
        L = np.linalg.norm(d)
        u = d / L
        n = np.array([-u[1], u[0]])
        rel = P - a
        t = rel @ u
        off = np.abs(rel @ n)
        sel = (t > corner_trim * L) & (t < (1 - corner_trim) * L) & (off < 6)
        pts = P[sel]
        if len(pts) < 10:
            pts = np.stack([a, b])
        vx, vy, x0, y0 = cv2.fitLine(pts.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((vx, vy, x0, y0))
    q = np.stack([_line_intersect(lines[(i - 1) % 4], lines[i]) for i in range(4)])
    return order_corners(q)


def refine_quad(rgb: np.ndarray, quad: np.ndarray, n_samples: int = 48, span: float = 5.0,
                corner_trim: float = 0.15, min_contrast: float = 15.0) -> np.ndarray:
    """Sub-pixel edge refinement on the *soft* green-dominance image: along each edge,
    sample profiles across the edge, take the 50% crossing between the inner and outer
    plateau levels, and Huber-fit a line through the crossings. Removes the ~0.5 px
    outward bias of the binary key (anti-aliased boundary pixels pass the threshold)."""
    f = rgb.astype(np.float32)
    gd = f[..., 1] - np.maximum(f[..., 0], f[..., 2])
    c = quad.mean(0)
    offs = np.linspace(-span, span, int(4 * span) + 1)
    lines = []
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        d = b - a
        L = np.linalg.norm(d)
        u = d / L
        n = np.array([-u[1], u[0]])
        if (c - a) @ n > 0:
            n = -n  # outward normal
        ts = np.linspace(corner_trim, 1 - corner_trim, n_samples) * L
        base = a[None] + ts[:, None] * u[None]
        P = base[:, None, :] + offs[None, :, None] * n[None, None, :]
        prof = cv2.remap(gd, P[..., 0].astype(np.float32), P[..., 1].astype(np.float32), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
        k = max(2, len(offs) // 5)
        inner, outer = prof[:, :k].mean(1), prof[:, -k:].mean(1)
        pts = []
        for s in range(n_samples):
            if inner[s] - outer[s] < min_contrast:
                continue
            half = 0.5 * (inner[s] + outer[s])
            p = prof[s]
            idx = np.where((p[:-1] >= half) & (p[1:] < half))[0]
            if len(idx) != 1:
                continue
            j = idx[0]
            o = offs[j] + (p[j] - half) / max(p[j] - p[j + 1], 1e-6) * (offs[1] - offs[0])
            pts.append(base[s] + o * n)
        if len(pts) < 6:
            lines.append((u[0], u[1], a[0], a[1]))
            continue
        vx, vy, x0, y0 = cv2.fitLine(np.array(pts, np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((vx, vy, x0, y0))
    q = np.stack([_line_intersect(lines[(i - 1) % 4], lines[i]) for i in range(4)])
    return order_corners(q)


def track_quad(frames: np.ndarray, max_jump_px: float = 12.0, **key_kw) -> tuple[np.ndarray, list[dict]]:
    """Corners (N,4,2) per frame, non-causally smoothed with [1,2,1]/4 (no lag)."""
    raw, info, prev = [], [], None
    for f in frames:
        try:
            q = fit_quad(screen_blob(f, prev, **key_kw))
            q = refine_quad(f, q)
            ok = True
        except Exception:  # pragma: no cover - only on pathological frames
            q, ok = (prev.copy() if prev is not None else None), False
        if prev is not None and ok and np.abs(q - prev).max() > max_jump_px:
            ok = False
        raw.append(q)
        info.append({"ok": ok})
        if ok:
            prev = q
    raw = np.array(raw, np.float64)
    bad = [i for i, d in enumerate(info) if not d["ok"]]
    good = [i for i, d in enumerate(info) if d["ok"]]
    for i in bad:  # linear interpolation from good neighbours
        lo = max([g for g in good if g < i], default=None)
        hi = min([g for g in good if g > i], default=None)
        if lo is not None and hi is not None:
            w = (i - lo) / (hi - lo)
            raw[i] = (1 - w) * raw[lo] + w * raw[hi]
        elif lo is not None:
            raw[i] = raw[lo]
        elif hi is not None:
            raw[i] = raw[hi]
    sm = raw.copy()
    if len(raw) >= 3:
        sm[1:-1] = 0.25 * raw[:-2] + 0.5 * raw[1:-1] + 0.25 * raw[2:]
    return sm, info


def polygon_sdf(poly: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Exact signed distance (negative inside) to a convex polygon on a pixel grid."""
    X, Y = np.meshgrid(xs.astype(np.float32), ys.astype(np.float32))
    poly = np.asarray(poly, np.float64)
    dmin = np.full(X.shape, np.inf, np.float32)
    inside = np.ones(X.shape, bool)
    # orientation sign so that "inside" is on the left/right consistently
    area = 0.5 * np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1])
    sgn = 1.0 if area > 0 else -1.0
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        d = b - a
        L2 = float(d @ d)
        px, py = X - a[0], Y - a[1]
        t = np.clip((px * d[0] + py * d[1]) / L2, 0, 1)
        dx, dy = px - t * d[0], py - t * d[1]
        dmin = np.minimum(dmin, np.sqrt(dx * dx + dy * dy))
        cross = d[0] * py - d[1] * px
        inside &= (sgn * cross) >= 0
    return np.where(inside, -dmin, dmin)


def inset_polygon(poly: np.ndarray, r) -> np.ndarray:
    """Move the edges of a convex polygon inward by r (scalar, or one value per edge
    i = corner i -> corner i+1; r<0 grows)."""
    poly = np.asarray(poly, np.float64)
    rs = np.broadcast_to(np.asarray(r, np.float64), (len(poly),))
    c = poly.mean(0)
    lines = []
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        u = (b - a) / np.linalg.norm(b - a)
        n = np.array([-u[1], u[0]])
        if (c - a) @ n < 0:
            n = -n
        lines.append((u[0], u[1], *(a + rs[i] * n)))
    return np.stack([_line_intersect(lines[i - 1], lines[i]) for i in range(len(poly))])


def quad_matte(quad: np.ndarray, hw: tuple[int, int], radius: float = 10.0, inset=1.5,
               feather: float = 1.0) -> np.ndarray:
    """Antialiased rounded-corner matte (float32 0..1) of the screen quad. ``inset`` is
    a scalar or per-edge [top, right, bottom, left] (negative grows onto the bezel)."""
    H, W = hw
    r = max(radius, 0.0)
    core = inset_polygon(quad, np.asarray(inset, np.float64) + r)
    grow = max(0.0, -float(np.min(inset)))
    x0, y0 = np.floor(quad.min(0) - 4 - grow).astype(int)
    x1, y1 = np.ceil(quad.max(0) + 4 + grow).astype(int)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W - 1), min(y1, H - 1)
    out = np.zeros((H, W), np.float32)
    if x1 <= x0 or y1 <= y0:
        return out
    d = polygon_sdf(core, np.arange(x0, x1 + 1), np.arange(y0, y1 + 1)) - r
    out[y0:y1 + 1, x0:x1 + 1] = np.clip(0.5 - d / max(feather, 1e-3), 0, 1)
    return out


def despill(rgb: np.ndarray, region: np.ndarray, strength: float = 1.0, desat: float = 0.8) -> np.ndarray:
    """Remove green spill on the phone bezel ring (weighted by ``region`` in 0..1):
    clamp green to max(r,b), then pull the remaining chroma toward neutral -- the
    bezel is black glass, so any colour there is light leaking from the screen."""
    f = rgb.astype(np.float32)
    w = np.clip(region, 0, 1) * strength
    lim = np.maximum(f[..., 0], f[..., 2])
    f[..., 1] = f[..., 1] * (1 - w) + np.minimum(f[..., 1], lim) * w
    lum = (0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2])[..., None]
    k = (w * desat)[..., None]
    f = f * (1 - k) + lum * k
    return np.clip(f + 0.5, 0, 255).astype(np.uint8)


def occluder_alpha(rgb: np.ndarray, quad: np.ndarray, band_px: float = 18.0, lo: float = 6.0,
                   hi: float = 26.0) -> np.ndarray:
    """Soft alpha (0..1) of skin-coloured occluders (fingertips) overlapping the screen
    edge. Only a band of ``band_px`` inside the quad boundary is considered, so the
    yellowish reflection patch (g >= r) and the stripes are never mistaken for skin."""
    H, W = rgb.shape[:2]
    x0, y0 = np.floor(quad.min(0) - 2).astype(int)
    x1, y1 = np.ceil(quad.max(0) + 2).astype(int)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W - 1), min(y1, H - 1)
    out = np.zeros((H, W), np.float32)
    roi = rgb[y0:y1 + 1, x0:x1 + 1].astype(np.float32)
    skin = np.clip((roi[..., 0] - roi[..., 1] - lo) / (hi - lo), 0, 1)
    skin *= np.clip((roi[..., 0] - roi[..., 2] - lo) / (hi - lo), 0, 1)
    d = polygon_sdf(quad, np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
    band = np.clip((band_px + d) / 4.0, 0, 1)  # 1 within band_px of the edge (d in [-band,0])
    skin = cv2.GaussianBlur(skin * band, (0, 0), 0.8)
    out[y0:y1 + 1, x0:x1 + 1] = np.clip(skin * 1.2, 0, 1)
    return out
