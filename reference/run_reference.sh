#!/usr/bin/env bash
# Render the reference transition from the committed fixtures (no face/segmentation models needed).
# usage: reference/run_reference.sh WORKDIR [front|global]   -> WORKDIR/out/reference_<mode>.mp4, frames in WORKDIR/trans_<mode>/
# needs: python with numpy, scipy, opencv; ffmpeg/ffprobe on PATH
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$(dirname "$HERE")"
W="$1"; MODE="${2:-global}"; PY="${PYTHON:-python3}"
mkdir -p "$W/in" "$W/frames/v" "$W/frames/m" "$W/out"
cp -n "$REPO/video/video.mp4" "$W/in/video.mp4"; cp -n "$REPO/video/movie.MOV" "$W/in/movie.MOV"
rm -rf "$W/analysis" "$W/seg"; cp -r "$HERE/fixtures/analysis" "$HERE/fixtures/seg" "$W/"
[ -f "$W/frames/v/0235.png" ] || ffmpeg -v error -i "$W/in/video.mp4" -fps_mode passthrough "$W/frames/v/%04d.png"   # 1280x720, 235 frames
[ -f "$W/frames/m/0341.png" ] || ffmpeg -v error -i "$W/in/movie.MOV" -fps_mode passthrough "$W/frames/m/%04d.png"   # 2796x1290 (rotation applied), 341 frames
COMMON=(--n 60 --res 1920x1080 --warp-mask 0 --cam 0.0,0.58 --head 0.25,0.53 --mu 0.20,0.58 --reveal 0.27,0.85 --soft 0.12 --body-pri 0.40 --color-amt 0.5)
if [ "$MODE" = global ]; then EXTRA=(--bg-mode global --bg 0.48,0.78 --bg-blur 12); else EXTRA=(); fi
rm -rf "$W/trans_$MODE"
"$PY" -I "$HERE/scripts/morph.py" "$W" "$W/trans_$MODE" "${COMMON[@]}" "${EXTRA[@]}" | grep -E "^user:|^lab"
"$PY" -I "$HERE/scripts/assemble2.py" "$W" "$W/trans_$MODE" "$W/out/reference_$MODE.mp4"
