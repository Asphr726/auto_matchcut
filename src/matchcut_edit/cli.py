"""Command line interface.

  python -m matchcut_edit.cli auto --a A.mp4 --b B.mp4 --out outputs/demo
  python -m matchcut_edit.cli render --config examples/pair.json --output-dir outputs/demo
  python -m matchcut_edit.cli inspect --config examples/pair.json
"""
from __future__ import annotations

import argparse
import json
import sys

from . import media, schema
from .pipeline import VARIANTS, run


def _variants(s):
    if not s or s == "all":
        return VARIANTS
    v = [x.strip() for x in s.split(",") if x.strip()]
    bad = set(v) - set(VARIANTS)
    if bad:
        raise SystemExit(f"unknown variants {sorted(bad)}; choose from {VARIANTS}")
    return v


def main(argv=None):
    ap = argparse.ArgumentParser(prog="matchcut_edit")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render", help="search + render from a JSON config")
    r.add_argument("--config", required=True)
    r.add_argument("--output-dir", required=True)
    a = sub.add_parser("auto", help="search + render from two video paths only")
    a.add_argument("--a", required=True)
    a.add_argument("--b", required=True)
    a.add_argument("--out", required=True)
    for p in (r, a):
        p.add_argument("--variants", default="all", help=f"comma list of {VARIANTS}")
        p.add_argument("--cache-dir", default="cache")
        p.add_argument("--reuse", action="store_true", help="re-render using cut/transform in existing report.json")
        p.add_argument("--no-models", action="store_true", help="classical structure-only mode (no server)")
    a.add_argument("--set", action="append", default=[], help="edit.<field>=<json value>, e.g. --set release_duration_s=0.8")
    i = sub.add_parser("inspect", help="validate config and print media info")
    i.add_argument("--config", required=True)
    args = ap.parse_args(argv)

    try:
        if args.cmd == "inspect":
            cfg = schema.load(args.config)
            out = {"pair_id": cfg.pair_id, "a": media.probe(cfg.video_a).to_dict(), "b": media.probe(cfg.video_b).to_dict(),
                   "edit": cfg.edit.__dict__}
            print(json.dumps(out, indent=2, ensure_ascii=False))
            return 0
        if args.cmd == "render":
            cfg = schema.load(args.config)
            out_dir = args.output_dir
        else:
            edit = {}
            for kv in args.set:
                if "=" not in kv:
                    raise schema.ConfigError(f"--set expects key=value (got {kv!r})")
                k, v = kv.split("=", 1)
                try:
                    edit[k.strip()] = json.loads(v)
                except json.JSONDecodeError:
                    edit[k.strip()] = v  # plain string, e.g. --set easing=linear
            cfg = schema.from_dict({"video_a": args.a, "video_b": args.b, "edit": edit})
            out_dir = args.out
        if args.no_models:
            cfg.use_models = False
        run(cfg, out_dir, cache_dir=args.cache_dir, variants=_variants(args.variants), reuse=args.reuse)
        return 0
    except (schema.ConfigError, media.MediaError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
