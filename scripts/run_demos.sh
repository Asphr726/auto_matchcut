#!/usr/bin/env bash
# Render the two demo pairs (1 -> 2, 1 -> 3) from final/assets.
# Both films are ~2.35:1, so B has almost no crop slack on A's canvas; we opt in to the
# "zoom then cut" push-in (A's last 0.75 s and B's start share a <=1.2x zoom) so B can be
# translated without black borders. The spec default keeps A unchanged (max_push_in=1).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
A="../assets/古典建筑1（Last Year at Marianbad）.mp4"
OPTS=(--set max_push_in=1.2 "$@")
$PY -m matchcut_edit.cli auto --a "$A" --b "../assets/古典建筑2（绝美之城）.mp4" --out outputs/marienbad_to_bellezza2 "${OPTS[@]}"
$PY -m matchcut_edit.cli auto --a "$A" --b "../assets/古典建筑3（绝美之城）.mp4" --out outputs/marienbad_to_bellezza3 "${OPTS[@]}"
# spec-default run (A untouched) for comparison
$PY -m matchcut_edit.cli auto --a "$A" --b "../assets/古典建筑2（绝美之城）.mp4" --out outputs/marienbad_to_bellezza2_nopush "$@"
