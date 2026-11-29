"""CLI: python -m matchcut_edit.portal {render,inspect,calibrate} --config cfg.json [--a A.mp4 --b B.mp4]

render     full transition -> <out>/portal.mp4 (+ report.json, debug/)
inspect    analysis only: tracking/anchor/stabilisation metrics + tower overlay
calibrate  zoomed, pixel-gridded crops of both towers for picking anchor points
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from .config import PortalConfig, PortalConfigError


def _cfg(args) -> PortalConfig:
    cfg = PortalConfig.load(args.config)
    if args.a:
        cfg.a = str(Path(args.a).resolve())
    if args.b:
        cfg.b = str(Path(args.b).resolve())
    for kv in args.set or []:
        k, v = kv.split("=", 1)
        d = cfg.to_dict()
        d[k] = json.loads(v)
        cfg = PortalConfig.from_dict(d)
    return cfg


def _grid(img, x0, y0, s, step=5):
    im = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2RGB)
    for k in range(0, im.shape[0] // s, step):
        major = (y0 + k) % 10 == 0
        cv2.line(im, (0, k * s), (im.shape[1], k * s), (255, 0, 0) if major else (120, 0, 0), 1)
        if major:
            cv2.putText(im, str(y0 + k), (2, k * s + 12), 0, 0.4, (255, 0, 0), 1)
    for k in range(0, im.shape[1] // s, step):
        major = (x0 + k) % 10 == 0
        cv2.line(im, (k * s, 0), (k * s, im.shape[0]), (255, 255, 0) if major else (110, 110, 0), 1)
        if major:
            cv2.putText(im, str(x0 + k), (k * s + 2, im.shape[0] - 4), 0, 0.4, (255, 255, 0), 1)
    return im


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m matchcut_edit.portal", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["render", "inspect", "calibrate"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--a", help="override phone clip path")
    ap.add_argument("--b", help="override film clip path")
    ap.add_argument("--output-dir", default="outputs/portal")
    ap.add_argument("--set", action="append", help="override a config key: key=<json>")
    ap.add_argument("--no-debug", action="store_true")
    args = ap.parse_args(argv)
    try:
        cfg = _cfg(args)
    except (PortalConfigError, ValueError, OSError) as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    from .. import media

    try:
        if args.cmd == "render":
            from .render import render_portal

            rep = render_portal(cfg, out, debug=not args.no_debug)
            keys = ("n_out", "seam", "end_M_minus_F_max", "end_frame_vs_fullframe", "frame_diff_spikes", "a_uncovered_px_max", "output")
            print(json.dumps({k: rep[k] for k in keys}, indent=2))
        elif args.cmd == "inspect":
            from .diagnostics import overlay_for, seam_metric
            from .render import analyze

            an = analyze(cfg)
            cv2.imwrite(str(out / "tower_overlay.png"), cv2.cvtColor(overlay_for(an), cv2.COLOR_RGB2BGR))
            info = {"b_active": an.b_active, "a_dropped": an.a_dropped,
                    "seam": seam_metric(an),
                    "spire_ecc_min": min(an.S_info["spire_ecc"]), "tower_ecc": an.G_info["tower_ecc"][:80:8]}
            print(json.dumps(info, indent=2, default=float))
        else:  # calibrate
            from . import anchor as anc

            a0 = media.read_frames(cfg.a, cfg.fps, tuple(cfg.size), 0, 1)[0]
            b0 = media.read_frames(cfg.b, cfg.fps, None, cfg.anchor.b_ref_frame, cfg.anchor.b_ref_frame + 1)[0]
            na = np.clip(anc.a_nonsky(a0, (555, 115, 610, 200), (615, 640)) * 4, 0, 255).astype(np.uint8)
            nb = np.clip(anc.a_nonsky(b0, (240, 135, 300, 260), (300, 330)) * 1.5, 0, 255).astype(np.uint8)
            cv2.imwrite(str(out / "calib_a_tower.png"), cv2.cvtColor(_grid(na, 555, 115, 8), cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(out / "calib_b_tower.png"), cv2.cvtColor(_grid(nb, 240, 135, 5), cv2.COLOR_RGB2BGR))
            print(f"wrote {out}/calib_a_tower.png, {out}/calib_b_tower.png")
    except media.MediaError as e:
        print(f"media error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
