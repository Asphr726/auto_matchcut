# matchcut-morph

Create a person-to-person match-cut transition between two videos. Each key frame must contain one main person with a detectable face and shoulders. The output is silent. The current source geometry and frame selection are tuned to the supplied reference video pair; general support for other footage is future work.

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
matchcut-morph -a video/video.mp4 -b video/movie.MOV -o outputs/person_ref
```

Repeat `--set KEY=VALUE` to change person transition parameters. Values accept JSON numbers and arrays; quote arrays for the shell. For the expanding front background variant:

```bash
matchcut-morph -a video/video.mp4 -b video/movie.MOV -o outputs/person_front \
  --set bg_mode=front
```

Intervals below are fractions of transition progress, from 0 to 1. Defaults reproduce the global reference.

| Key | Default | Meaning |
| --- | --- | --- |
| `n` | `60` | Transition frames (2 seconds at 30 fps) |
| `user_stop` | `0.28` | A slows to a stop over this initial interval |
| `film_go` | `[0.55,1.0]` | B accelerates to full speed |
| `cam` | `[0.0,0.58]` | Push-in interval |
| `mu` | `[0.20,0.58]` | Shape interpolation interval |
| `head` | `[0.25,0.53]` | Head texture transition interval |
| `reveal` | `[0.27,0.85]` | Body and background reveal interval |
| `soft` | `0.12` | Reveal front width as a fraction of image diagonal |
| `noise_amp` | `0.07` | Reveal front noise amplitude |
| `body_pri` | `0.40` | Priority given to revealing the person |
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
| `bg` | `[0.48,0.78]` | Global background dissolve interval |
| `bg_blur` | `12` | Global background blur in output pixels |
| `res` | `[1920,1080]` | Output width and height |

### Fixtures mode

To skip model analysis, provide both a reference-format alignment JSON and segmentation directory:

```bash
matchcut-morph -a video/video.mp4 -b video/movie.MOV -o outputs/person_fixtures \
  --set fixtures_align_pts=reference/fixtures/analysis/align_pts.json \
  --set fixtures_seg_dir=reference/fixtures/seg
```

The segmentation directory contains `{u,m}_{head,headneck,person}.png`. Fixtures must correspond to the input key frames.

### Outputs

The output directory contains `morph.mp4`, `report.md`, `contact_sheet.png`, `transition_meta.json`, `analysis/align_pts.json`, and the `seg/` masks. The report records geometry, timing, camera tracking and render measurements.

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
