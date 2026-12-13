"""Join two videos with a person-to-person match-cut transition."""
from __future__ import annotations

import argparse
import json
import math
import sys


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="matchcut-morph",
        description="Join two videos with a person-to-person match-cut transition.")
    ap.add_argument("-a", "--video-a", dest="video_a", help="first video (cut away from)")
    ap.add_argument("-b", "--video-b", dest="video_b", help="second video (cut into)")
    ap.add_argument("-o", "--output-dir",
                    help="output folder (morph.mp4, report.md, contact_sheet.png, analysis/, seg/)")
    presets = ("person_global", "person_reference", "person_front")
    ap.add_argument("-p", "--preset", choices=presets, default="person_global",
                    help="person preset before --set overrides (default: person_global)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="PersonEdit parameter, e.g. fps=30, audio=false, bg_mode=front; pair fixtures_align_pts "
                         "with fixtures_seg_dir to skip analysis (repeatable)")
    return ap


def _parse_value(value: str):
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def _person_edit(values, preset="person_global"):
    from .person.config import PersonEdit

    defaults = PersonEdit().to_dict()
    unknown = values.keys() - defaults.keys()
    if unknown:
        raise ValueError(f"unknown PersonEdit keys: {sorted(unknown)}")
    for key, value in values.items():
        if key in ("bg_mode", "key_frames", "flip_b", "align", "fps", "audio"):
            continue  # Validated by PersonEdit.
        elif key == "res":
            if (not isinstance(value, (list, tuple)) or len(value) != 2 or
                    any(type(v) is not int or v < 12 or v % 2 for v in value)):
                raise ValueError("res must be a pair of even integers >= 12")
        elif isinstance(defaults[key], tuple) or key in ("glasses_fade", "bg_blur_in", "bg_blur_out"):
            if key in ("bg", "glasses_fade", "bg_blur_in", "bg_blur_out") and value is None:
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
    # Keep the legacy bg_mode switch equivalent to choosing the matching preset.
    presets = {"person_global": PersonEdit.global_preset,
               "person_reference": PersonEdit, "person_front": PersonEdit.front}
    base = presets[preset]()
    mode = values.get("bg_mode", base.bg_mode)
    if mode != base.bg_mode:
        base = PersonEdit.front() if mode == "front" else PersonEdit.global_preset()
    return PersonEdit.from_dict({**base.to_dict(), **values})


def _person_main(args) -> int:
    values = {}
    for item in args.set:
        if "=" not in item:
            raise ValueError(f"--set expects KEY=VALUE (got {item!r})")
        key, value = item.split("=", 1)
        values[key.strip()] = _parse_value(value)
    fixtures = {}
    for name in ("fixtures_align_pts", "fixtures_seg_dir"):
        if name in values:
            value = values.pop(name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a nonempty path")
            fixtures[name] = value
    if len(fixtures) == 1:
        raise ValueError("fixtures_align_pts and fixtures_seg_dir must be provided together")
    edit = _person_edit(values, args.preset)
    for name in ("video_a", "video_b", "output_dir"):
        if not getattr(args, name):
            raise ValueError(f"--{name.replace('_', '-')} is required")

    from .person.pipeline import render_film
    render_film(args.video_a, args.video_b, args.output_dir, edit, **fixtures)
    return 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _person_main(args)
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
