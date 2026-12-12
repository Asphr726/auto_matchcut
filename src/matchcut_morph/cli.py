"""Join two videos with a silent person transition or a mask-based object morph.

    matchcut-morph -a video/video.mp4 -b video/movie.MOV -o out/
    matchcut-morph --pipeline object --config pair.json -o out/ --background snap --face
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

PAIR_FLAGS = {  # flag dest -> config field
    "video_a": "video_a", "video_b": "video_b", "mask_a": "mask_a", "mask_b": "mask_b",
    "frame_a": "anchor_frame_a", "time_a": "anchor_time_a_s", "frame_b": "anchor_frame_b", "time_b": "anchor_time_b_s",
    "mask_seq_a": "mask_sequence_a", "mask_seq_b": "mask_sequence_b",
}
EDIT_FLAGS = {"preset": "preset", "background": "background_mode", "duration": "morph_duration_s",
              "pre_a": "pre_a_s", "post_b": "post_b_s", "max_push_in": "max_push_in"}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="matchcut-morph",
        description="Join two videos with a silent person transition. Use --pipeline object for "
                    "manual masks, matched frames, style presets and audio.")
    ap.add_argument("--pipeline", choices=["object", "person"], default="person",
                    help="rendering pipeline (default: person)")
    g = ap.add_argument_group("inputs (or put them in --config)")
    g.add_argument("-a", "--video-a", dest="video_a", help="first video (cut away from)")
    g.add_argument("-b", "--video-b", dest="video_b", help="second video (cut into)")
    g.add_argument("--mask-a", help="subject mask on A's matched frame (PNG, white = subject; or .npy)")
    g.add_argument("--mask-b", help="subject mask on B's matched frame")
    g.add_argument("--frame-b", type=int, help="B's matched frame (0-based, at B's own frame rate)")
    g.add_argument("--time-b", type=float, help="B's matched time in seconds (instead of --frame-b)")
    g.add_argument("--frame-a", type=int, help="A's matched frame (default: A's last frame)")
    g.add_argument("--time-a", type=float, help="A's matched time in seconds (instead of --frame-a)")
    g.add_argument("--mask-seq-a", help="optional per-frame masks for A (.npz with masks + frame_indices, or a PNG folder)")
    g.add_argument("--mask-seq-b", help="optional per-frame masks for B")
    g.add_argument("--config", help="pair JSON (same field names as the README); command-line flags override it")
    ap.add_argument("-o", "--output-dir", help="output folder (morph.mp4, report.md, diagnostics)")
    s = ap.add_argument_group("style")
    s.add_argument("--preset", choices=["silky", "rhythmic", "portal", "zoom_morph"])
    s.add_argument("--background", choices=["short_dissolve", "snap", "object_reveal"],
                   help="how the background changes from A's world to B's")
    s.add_argument("--duration", type=float, help="morph length in seconds (default 0.8)")
    s.add_argument("--pre-a", type=float, help="keep only this many seconds of A before the morph (default: all of A)")
    s.add_argument("--post-b", type=float, help="keep only this many seconds of B after the morph (default: rest of B)")
    s.add_argument("--max-push-in", type=float, help="max zoom into A's end when B's subject is larger (default 1.25)")
    s.add_argument("--face", action="store_true", help="also align eyes / nose / mouth (MediaPipe is included in the base install)")
    s.add_argument("--sam2", action="store_true", help="propagate masks with SAM 2 (needs the 'sam2' extra)")
    s.add_argument("--mute", action="store_true", help="no soundtrack (default: A's sound crossfades into B's)")
    s.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="edit parameter, e.g. --set bg_mode=front, or pair fixtures_align_pts "
                        "with fixtures_seg_dir to skip person analysis (repeatable)")
    ap.add_argument("--variants", default=None,
                    help="also render comparison versions: 'all' or a list of short_dissolve,snap,object_reveal,"
                         "aligned_hard_cut,full_dissolve")
    ap.add_argument("--inspect", action="store_true", help="validate the inputs, print the resolved config and exit")
    return ap


def _parse_value(v: str):
    try:
        return json.loads(v)
    except json.JSONDecodeError:
        return v


def _raw_config(args) -> tuple[dict, str | None]:
    raw, base = {}, None
    if args.config:
        with open(args.config, encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, dict):
            raise ValueError("config must be a JSON object")
        base = str(Path(args.config).resolve().parent)
    for flag, key in PAIR_FLAGS.items():
        v = getattr(args, flag)
        if v is not None:
            raw[key] = v
            # a flag for one kind of anchor replaces the other kind given in the config
            other = {"anchor_frame_a": "anchor_time_a_s", "anchor_time_a_s": "anchor_frame_a",
                     "anchor_frame_b": "anchor_time_b_s", "anchor_time_b_s": "anchor_frame_b"}.get(key)
            if other and getattr(args, next(f for f, k in PAIR_FLAGS.items() if k == other)) is None:
                raw.pop(other, None)
    edit = raw.get("edit") or {}
    if not isinstance(edit, dict):
        raise ValueError("edit must be an object")
    for flag, key in EDIT_FLAGS.items():
        v = getattr(args, flag)
        if v is not None:
            edit[key] = v
    if args.face:
        edit["face_landmarks"] = "auto"
    if args.sam2:
        edit["mask_propagation"] = "sam2"
    if args.mute:
        edit["audio_mode"] = "mute"
    for kv in args.set:
        if "=" not in kv:
            raise ValueError(f"--set expects KEY=VALUE (got {kv!r})")
        k, v = kv.split("=", 1)
        edit[k.strip()] = _parse_value(v)
    raw["edit"] = edit
    return raw, base


def _person_edit(values):
    from .person.config import PersonEdit

    defaults = PersonEdit().to_dict()
    unknown = values.keys() - defaults.keys()
    if unknown:
        raise ValueError(f"unknown PersonEdit keys: {sorted(unknown)}")
    for key, value in values.items():
        if key == "bg_mode":
            continue  # PersonEdit validates the mode.
        elif key == "res":
            if (not isinstance(value, (list, tuple)) or len(value) != 2 or
                    any(type(v) is not int or v < 12 or v % 2 for v in value)):
                raise ValueError("res must be a pair of even integers >= 12")
        elif isinstance(defaults[key], tuple):
            if key == "bg" and value is None:
                continue
            if (not isinstance(value, (list, tuple)) or len(value) != 2 or
                    any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                        for v in value) or value[0] >= value[1]):
                raise ValueError(f"{key} must be an increasing pair of finite numbers")
        elif key in ("n", "seed"):
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{key} must be an integer")
        elif isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{key} must be a finite number")
    if values.get("bg_mode") == "front":
        values.update(bg=None, bg_blur=0)
    return PersonEdit.from_dict(values)


def _person_main(args) -> int:
    object_flags = (PAIR_FLAGS.keys() - {"video_a", "video_b"}) | EDIT_FLAGS.keys() | {"variants"}
    for name in sorted(object_flags):
        if getattr(args, name) is not None:
            raise ValueError(f"--{name.replace('_', '-')} is only available with --pipeline object")
    for name in ("face", "sam2", "mute", "inspect"):
        if getattr(args, name):
            raise ValueError(f"--{name} is only available with --pipeline object")

    raw, base = _raw_config(args)
    unknown = raw.keys() - {"video_a", "video_b", "edit"}
    if unknown:
        raise ValueError(f"unknown person config keys: {sorted(unknown)}")
    values = raw["edit"]
    overrides = {item.split("=", 1)[0].strip() for item in args.set}
    fixtures = {}
    for name in ("fixtures_align_pts", "fixtures_seg_dir"):
        if name in values:
            value = values.pop(name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a nonempty path")
            fixtures[name] = str(Path(base) / value) if base and name not in overrides else value
    if len(fixtures) == 1:
        raise ValueError("fixtures_align_pts and fixtures_seg_dir must be provided together")
    edit = _person_edit(values)

    def source(name):
        value = raw.get(name)
        if not isinstance(value, str) or not value:
            raise ValueError(f"--{name.replace('_', '-')} is required")
        if getattr(args, name) is None and base:
            return str(Path(base) / value)
        return value

    a, b = source("video_a"), source("video_b")
    if not args.output_dir:
        raise ValueError("--output-dir is required")
    from .person.pipeline import render_film
    n = render_film(a, b, args.output_dir, edit, **fixtures)
    print(f"morph.mp4: {n} frames = {n / 30:.2f}s -> {args.output_dir}")
    return 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.pipeline == "person":
        try:
            return _person_main(args)
        except (ValueError, RuntimeError, OSError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2

    from . import config as MC
    from . import media
    from .masks import MaskError

    try:
        raw, base = _raw_config(args)
        cfg = MC.from_dict(raw, base_dir=base)
        if args.inspect:
            out = {"a": media.probe(cfg.video_a).to_dict(), "b": media.probe(cfg.video_b).to_dict(), "config": cfg.to_dict()}
            print(json.dumps(out, indent=2, ensure_ascii=False, default=str))
            return 0
        if not args.output_dir:
            raise MC.ConfigError("--output-dir is required")
        from .renderer import VARIANT_FILES, render_morph_pair

        if args.variants == "all":
            variants = list(VARIANT_FILES)
        else:
            variants = [v.strip() for v in (args.variants or "").split(",") if v.strip()]
            bad = set(variants) - set(VARIANT_FILES)
            if bad:
                raise MC.ConfigError(f"unknown variants {sorted(bad)}; choose from {sorted(VARIANT_FILES)}")
        rep = render_morph_pair(cfg, args.output_dir, variants or [cfg.edit.background_mode])
        sel = rep["variants"]["morph"]
        n = rep["timeline"]["total_frames"]
        print(f"morph.mp4: {sel['status']} ({sel['rendered_as']}), {n} frames = {n / rep['timeline']['fps']:.2f}s "
              f"-> {args.output_dir}")
        for w in rep["warnings"] + rep["fallback_reasons"]:
            print(f"  note: {w}")
        return 0
    except (MC.ConfigError, media.MediaError, MaskError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
