# matchcut-morph

Create a person-to-person match-cut transition between two videos. The renderer can align faces or match segmented subjects seen from behind. The output uses clip A's frame rate by default (or the `fps` setting) and carries available source audio with a short crossfade. The default source geometry is tuned to the supplied reference video pair.

## Install

Python 3.11 or 3.12 is required. From the repository root:

```bash
python -m venv .venv
. .venv/bin/activate
.venv/bin/python -m pip install -e '.[dev]'
```

The examples below assume the environment is activated. Without activation, use `.venv/bin/matchcut-morph`.

Automatic analysis downloads InsightFace `buffalo_l`, MediaPipe `pose_landmarker_heavy`, and `selfie_multiclass` models on first use. They are cached under `~/.cache/matchcut_morph`; set `MATCHCUT_MODEL_DIR` to choose another directory. See [THIRD_PARTY.md](THIRD_PARTY.md) for model licensing information.

## Usage

```bash
matchcut-morph -a video/video.mp4 -b video/movie.MOV -o outputs/person_global
```

Choose a preset with `--preset` or `-p`.

- `person_global` (default) starts the head switch first, then switches the person and background together under a held defocus that clears after the switch. B starts moving as the head switch begins, so it does not hold still after the switch. Detected eyeglass frames from A fade so they don't linger over B's face.
- `person_reference` reproduces the original global reference film using `PersonEdit()`. It leaves glasses untouched and uses the original body and background timing.
- `person_front` reveals B with an expanding front.

Repeat `--set KEY=VALUE` to override the preset, regardless of argument order. Values accept JSON numbers, booleans, null and arrays. Quote arrays for the shell. For example, `--set glasses_fade=null` keeps A's glasses and `--set bg_mode=front` selects the front preset.

```bash
matchcut-morph -a video/video.mp4 -b video/movie.MOV -o outputs/person_front \
  --preset person_front --set n=72
```

Use `--set fps=30` to write the complete film at 30 fps, or `--set audio=false` for a silent film. The source sections are sampled at the output rate. Audio plays at normal speed, aligned to A before the transition and B after it, with a 0.5-second equal-power crossfade centred on the head switch. Missing or exhausted audio is silent. The audio sample rate is preserved when both sources agree and the AAC encoder supports that rate, otherwise 48 kHz is used. Audio origins use decoded timestamps to account for encoder priming. The report estimates the maximum audio/video drift caused by snapping a source frame rate to its nominal rate.

### Choosing the cut

By default, the renderer samples every third native frame in roughly the last second of A and the first second of B. It compares face yaw and pitch, face-box size and sharpness inside each box. A penalty for trimming favours the clip boundaries. A slows to rest on its selected frame and B accelerates from its selected frame. Footage after A's key frame and before B's key frame is omitted. Use `--set key_frames=ends` to keep both boundaries.

The report shows the best two matches when available. Lower scores win. Face analysis uses the largest face and records a note when several are present. If either side has no detectable face in its search window or at a requested endpoint, the renderer switches to subject alignment and reports a warning. Missing shoulders in face mode still stop the render. Opposite yaw signs trigger a warning. To mirror B throughout selection, analysis, transition and playback, use `--set flip_b=true`.

Nearly equal face sizes use translation. A smaller face in B produces a pull-out. The push-in is capped at 2.5×, with any remaining size difference handled by the landmark warp.

### Matching people seen from behind

Use `--set align=subject` to skip face detection. For example,

```bash
matchcut-morph -a video/legally_blonde_in.MOV -b video/legally_blonde.mp4 -o outputs/cut1 \
  --set align=subject --set 'head=[0.22,0.42]' --set 'film_go=[0.14,0.26]' --set user_stop=0.30
```

Subject mode always keeps both clip boundaries. It aligns A's last frame to the B frame playing halfway through `head`, using the largest hair regions. If either hair region covers less than 0.1% of the output, it uses the largest person regions instead. The report gives the overlap (IoU), scale, translation and zero-based B alignment frame.

The camera scales and translates both layers into B's detected window. The whole person dissolves over `head` and the background uses the global `bg` ramp and defocus settings. Subject mode uses the nearest source frame on each speed ramp and segments each distinct frame once. It skips landmark warping and glasses fading.

### Edit parameters

Intervals below are fractions of transition progress, from 0 to 1. Defaults shown are for `person_global`. `PersonEdit()` and `person_reference` use the reference values.

| Key | Default | Meaning |
| --- | --- | --- |
| `align` | `face` | Try face alignment with automatic fallback, or force `subject` |
| `key_frames` | `auto` | Search for a match or use `ends` for A's last and B's first frame |
| `flip_b` | `false` | Mirror B horizontally |
| `fps` | `null` | Output frames per second; `null` uses A's rate |
| `audio` | `true` | Include available source audio; set to `false` for silent output |
| `duration` | `4/3` | Transition length in seconds when `n` is not set: 40 frames at 30 fps. `person_reference` uses 2 |
| `n` | `round(duration × fps)` | Transition frame count. An explicit count overrides `duration` |
| `user_stop` | `0.28` | A slows to a stop over this initial interval |
| `film_go` | `[0.30,0.70]` | B accelerates from its key frame to full speed over this interval |
| `cam` | `[0.0,0.58]` | Push-in interval |
| `mu` | `[0.20,0.58]` | Shape interpolation interval |
| `head` | `[0.25,0.50]` | Head texture transition interval |
| `glasses_fade` | `[0.22,0.36]` | Fade detected glasses from A over this interval. Set to `null` to disable |
| `reveal` | `[0.28,0.52]` | Body reveal interval |
| `soft` | `0.12` | Reveal front width as a fraction of image diagonal |
| `noise_amp` | `0.07` | Reveal front noise amplitude |
| `body_pri` | `0.7` | Priority given to revealing the person |
| `head_grow` | `0.05` | Head region dilation relative to weight-map width |
| `excl_body` | `1.0` | Exclude B's clothing from head weight |
| `color_amt` | `0.5` | Colour transfer amount |
| `color_u` | `[0.05,0.50]` | A colour transfer interval |
| `color_m` | `[0.50,1.0]` | B colour transfer interval |
| `sharpen` | `0.6` | A layer sharpening strength |
| `valid_feather` | `30` | Valid-region feather width in design pixels |
| `seed` | `3` | Reveal noise seed |
| `warp_mask` | `0` | Restriction of deformation to the person region |
| `bg_mode` | `global` | `global` or `front` background reveal |
| `bg` | `[0.30,0.48]` | Global background dissolve interval |
| `bg_blur` | `26` | Global background blur in output pixels |
| `bg_blur_in` | `[0.20,0.32]` | Interval for background defocus to rise; set both blur intervals to `null` for triangular defocus |
| `bg_blur_out` | `[0.46,0.60]` | Interval for background defocus to fall; set both blur intervals to `null` for triangular defocus |
| `res` | `[1920,1080]` | Output width and height; must be 16:9 (other aspect ratios are rejected) |

### Fixtures mode

To skip model analysis, provide both a reference-format alignment JSON and segmentation directory:

```bash
matchcut-morph -a video/video.mp4 -b video/movie.MOV -o outputs/person_fixtures \
  --set fixtures_align_pts=reference/fixtures/analysis/align_pts.json \
  --set fixtures_seg_dir=reference/fixtures/seg
```

The segmentation directory contains `{u,m}_{head,headneck,person}.png`. Fixtures bypass the key-frame search and must match the clip boundaries. When using `flip_b=true`, supply B fixtures analysed in the mirrored orientation.

### Outputs

The output directory contains `morph.mp4`, `report.md`, `contact_sheet.png` and `transition_meta.json`. The report records alignment, geometry, timing and render measurements. Face mode also saves `analysis/align_pts.json` and the `seg/` masks for fixture reuse.

## Reference and tests

The reference script needs the two videos under `video/`, the committed fixtures, Python with NumPy, SciPy and OpenCV, and `ffmpeg` and `ffprobe` on `PATH`. Use a fresh work directory: the script replaces its `analysis/`, `seg/`, and selected transition-frame directory.

```bash
PYTHON="$PWD/.venv/bin/python" reference/run_reference.sh /tmp/matchcut-reference global
# Use front instead of global for the front variant.
```

The reference frames are written to `/tmp/matchcut-reference/trans_global/` and the assembled reference to `/tmp/matchcut-reference/out/`. Run the acceptance tests and full suite from the repository root:

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_person_reference.py tests/test_person_film.py tests/test_person_analysis.py
PYTHONPATH=src .venv/bin/python -m pytest -q -p no:cacheprovider
```

Some acceptance cases require the source videos, reference outputs, or cached models and are skipped when those assets are unavailable. See [IMPROVEMENT_REPORT.md](IMPROVEMENT_REPORT.md) for acceptance thresholds and implementation details.
