"""End-to-end: features (remote GPU) -> cut search + alignment (local) -> render ->
diagnostics + report. Selection is kept separate from rendering; the chosen cut and
transform are serialised in report.json and can be re-rendered with ``--reuse``."""
from __future__ import annotations

import json
import math
import os
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

from . import diagnostics as D
from . import geometry as G
from .cut_search import ANALYSIS_WIDTH, CutResult, PairAnalysis, _jsonable, b_motion_after, mask_reliable
from .render import load_segments, push_matrix, render
from .schema import PairConfig

VARIANTS = ["raw_concat", "hard_cut", "aligned_hard_cut", "anchor_release", "dissolve", "shape_reveal"]


def get_features(cfg: PairConfig, cache_dir: str, log=print) -> tuple[dict | None, list[str]]:
    warnings = []
    if not cfg.use_models or os.environ.get("MATCHCUT_NO_MODELS") == "1":
        return None, ["models disabled: classical structure-only mode"]
    try:
        from .remote import ensure_features

        feats = ensure_features([cfg.video_a, cfg.video_b], cache_dir, fps=cfg.edit.output_fps, width=ANALYSIS_WIDTH)
        return {k: str(v) for k, v in feats.items()}, warnings
    except Exception as e:  # network/server failure must not block the MVP
        msg = f"remote feature extraction failed ({type(e).__name__}: {e}); continuing without models"
        log("[warn] " + msg)
        return None, [msg]


def cut_from_report(rep: dict) -> CutResult:
    c = rep["cut"]
    return CutResult(frame_index_a_last=c["frame_index_a_last"], frame_index_b_first=c["frame_index_b_first"],
                     time_a_s=c["time_a_s"], time_b_s=c["time_b_s"],
                     transform_b_to_a=np.asarray(rep["transform"]["matrix"]), score_terms=c["score_terms"],
                     cost=c["cost"], confidence_label=c["confidence_label"], fallback_reason=c["fallback_reason"],
                     method=rep["transform"]["method"], top_candidates=rep["top_candidates"],
                     segment_a=tuple(c["segment_a"]), segment_b=tuple(c["segment_b"]),
                     push_in=float(rep["transform"].get("push_in", 1.0)))


def run(cfg: PairConfig, out_dir: str, cache_dir: str = "cache", variants=None, reuse: bool = False, log=print) -> dict:
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    e = cfg.edit
    variants = variants or VARIANTS
    warnings: list[str] = []

    feats, w = get_features(cfg, cache_dir, log)
    warnings += w
    pa = PairAnalysis(cfg, cache_dir, feats, log=log)
    canvas = pa.canvas
    geom = {"crop_a": pa.A.crop, "crop_b": pa.B.crop, "plan": pa.plan}
    models_used = []
    if pa.A.dino is not None and pa.B.dino is not None:
        models_used.append("DINOv2-B (facebook/dinov2-base)")
    if "birefnet" in (pa.A.saliency_source, pa.B.saliency_source):
        models_used.append("BiRefNet_lite (ZhengPeng7/BiRefNet_lite)")

    rep_path = out / "report.json"
    prev = None
    if reuse and rep_path.exists():
        prev = json.loads(rep_path.read_text(encoding="utf-8"))
        cut = cut_from_report(prev)
        cut.notes = list(prev.get("cut", {}).get("notes", []))
        cut.cost_surface = prev.get("cut_cost_surface")
        cut.segment_a, cut.segment_b = pa.segments(cut.frame_index_a_last, cut.frame_index_b_first)
        log("[pipeline] reusing cut/transform from existing report.json")
    else:
        log("[pipeline] searching cut point ...")
        cut = pa.search()
    t_search = time.time() - t0
    log(f"[pipeline] cut A#{cut.frame_index_a_last} ({cut.time_a_s:.2f}s) -> B#{cut.frame_index_b_first} "
        f"({cut.time_b_s:.2f}s), method={cut.method}, cost={cut.cost:.3f}, conf={cut.confidence_label}")

    # anchor pivot on the canvas: A's salient-mask centroid if reliable, else canvas centre
    pivot = None
    a_mask_canvas = None
    i = cut.frame_index_a_last
    if pa.A.saliency is not None and mask_reliable(pa.A.saliency[i]):
        m = pa._to_canvas_an(pa.A.saliency[i])
        k = cv2.moments((m > 0.5).astype(np.uint8))
        if k["m00"] > 0:
            pivot = (k["m10"] / k["m00"] / pa.c, k["m01"] / k["m00"] / pa.c)
            a_mask_canvas = m
    if pivot is None:
        pivot = ((canvas[0] - 1) / 2, (canvas[1] - 1) / 2)
    # A's last frame is displayed pushed-in by cut.push_in: the on-screen anchor moves with it
    pivot_disp = tuple(G.apply(push_matrix(canvas, cut.push_in), [pivot])[0])

    t1 = time.time()
    outputs = {}
    R = np.asarray(cut.transform_b_to_a)
    is_identity = np.allclose(R, G.identity(), atol=1e-6) and cut.push_in <= 1.0 + 1e-9
    a_shot_end = next(t for s_, t in pa.A.shots if s_ <= cut.frame_index_a_last < t) if e.clip_to_shot else pa.A.n
    seg = load_segments(cfg, cut, geom, after_frames=int(round(e.reveal_duration_s * e.output_fps)) + 1,
                        a_shot_end=a_shot_end)
    release_meta = None
    for v in variants:
        if v == "raw_concat":
            # naive baseline: no search -> end of A / start of B, native framing
            from .cut_search import CutResult as _CR

            naive = _CR(frame_index_a_last=pa.A.n - 1, frame_index_b_first=0, time_a_s=(pa.A.n - 1) / e.output_fps,
                        time_b_s=0.0, transform_b_to_a=G.identity(), score_terms={}, cost=float("nan"),
                        confidence_label="n/a", fallback_reason=None, method="none")
            naive.segment_a, naive.segment_b = pa.segments(pa.A.n - 1, 0)
            nseg = load_segments(cfg, naive, geom)
            meta = render(cfg, naive, nseg, "hard_cut", str(out / "raw_concat.mp4"), pa.plan)
            meta["note"] = "ablation: no cut search, no alignment (A end -> B start)"
        else:
            path = str(out / f"{v}.mp4")
            meta = render(cfg, cut, seg, v, path, pa.plan, pivot=pivot_disp, a_mask_canvas=a_mask_canvas)
            if v in ("aligned_hard_cut", "anchor_release") and is_identity:
                meta["fallback"] = True
                meta["note"] = "no reliable transform -> identical to hard_cut framing"
            if v == "anchor_release":
                release_meta = meta
                pl = meta.get("path_log") or {}
                if pl.get("release_below_minimum"):
                    warnings.append(f"release shortened to {pl['release_frames']} frames (< min_release_s) because "
                                    "B's segment is short")
        meta.pop("_Rs", None)
        outputs[v] = {k: val for k, val in meta.items() if k != "path_log"}
        log(f"[pipeline] wrote {meta['path']} ({meta['n_frames']} frames)")
    t_render = time.time() - t1

    # diagnostics
    written = {}
    D.selected_cut_frames(str(out / "selected_cut_frames.png"), cfg, cut, geom)
    written["selected_cut_frames.png"] = str(out / "selected_cut_frames.png")
    if cut.top_candidates:
        D.contact_sheet(str(out / "cut_contact_sheet.png"), cfg, cut, geom)
        written["cut_contact_sheet.png"] = str(out / "cut_contact_sheet.png")
    if release_meta is not None:
        D.transform_timeline(str(out / "transform_timeline.png"), release_meta, e.output_fps, e.hold_s,
                             e.release_duration_s)
        written["transform_timeline.png"] = str(out / "transform_timeline.png")
    if D.cost_surface(str(out / "cost_surface.png"), cut, e.output_fps):
        written["cost_surface.png"] = str(out / "cost_surface.png")
    if prev is not None:  # --reuse: keep earlier outputs/diagnostics that still exist
        for k, v in (prev.get("outputs") or {}).items():
            if k not in outputs and os.path.exists(v.get("path", "")):
                outputs[k] = v
        for k, v in (prev.get("diagnostics") or {}).items():
            if k not in written and os.path.exists(v):
                written[k] = v

    p = G.decompose(R)
    warnings += [n for n in pa.notes if n not in warnings]
    warnings += [n for n in cut.notes if n and n not in warnings]
    if cut.fallback_reason:
        warnings.append(cut.fallback_reason)
    if cut.confidence_label == "low":
        warnings.append("low confidence: inspect selected_cut_frames.png / cut_contact_sheet.png before using")
    mb = b_motion_after(pa.B, cut.frame_index_b_first, int(e.hold_s * e.output_fps) + 3)
    if mb > 0.01:
        warnings.append(f"B moves fast right after the cut (mean flow {mb:.3f} frame-widths/frame): "
                        "the single cut-time transform may drift during the hold")
    report = {
        "pair_id": cfg.pair_id, "video_a": cfg.video_a, "video_b": cfg.video_b, "canvas": list(canvas), "output_size": list(pa.plan.output_wh), "canvas_offset": list(pa.plan.offset),
        "active_area": {"a": list(pa.A.crop), "b": list(pa.B.crop)},
        "ignore_regions": {"a": [list(b) for b in pa.A.ignore_boxes], "b": [list(b) for b in pa.B.ignore_boxes]},
        "config": _jsonable(cfg.to_dict()),
        "shots": {"a": pa.A.shots, "b": pa.B.shots},
        "cut": {
            "frame_index_a_last": cut.frame_index_a_last, "frame_index_b_first": cut.frame_index_b_first,
            "time_a_s": cut.time_a_s, "time_b_s": cut.time_b_s, "segment_a": list(cut.segment_a),
            "segment_b": list(cut.segment_b), "cost": cut.cost, "confidence_label": cut.confidence_label,
            "fallback_reason": cut.fallback_reason, "score_terms": _jsonable(cut.score_terms),
            "notes": list(cut.notes),
        },
        "cut_cost_surface": _jsonable(cut.cost_surface),
        "transform": {"method": cut.method, "matrix": R.tolist(),
                      "valid": bool(cut.fallback_reason is None and cut.score_terms.get("align", {}).get("feasible", True)),
                      "params": {"scale": math.exp(p[0]), "rotation_deg": math.degrees(p[1]), "tx": p[2], "ty": p[3]},
                      "effective_b_scale_at_cut": math.exp(p[0]) * cut.push_in,
                      "crop_fraction_at_cut": 1.0 - 1.0 / (cut.push_in ** 2),
                      "max_release_extra_zoom": (max((release_meta or {}).get("path_log", {}).get("extra_zoom", [1.0]))
                                                 if release_meta else None),
                      "pivot_canvas": list(pivot), "push_in": cut.push_in,
                      "note": "B is shown with push_in-zoom @ matrix @ cover-fit at the cut; A ends with the same push_in zoom (about the canvas centre)"},
        "top_candidates": _jsonable(cut.top_candidates),
        "models_used": models_used,
        "outputs": _jsonable(outputs),
        "diagnostics": written,
        "warnings": warnings,
        "runtime": {"search_s": t_search, "render_s": t_render, "total_s": time.time() - t0},
    }
    D.write_reports(str(out), report)
    if release_meta is not None:
        with open(out / "release_path.json", "w") as f:
            json.dump(_jsonable(release_meta.get("path_log")), f)
    log(f"[pipeline] done in {time.time() - t0:.1f}s -> {out}")
    return report


def copy_fallback(src: str, dst: str):
    shutil.copyfile(src, dst)
