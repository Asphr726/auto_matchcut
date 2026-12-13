"""Frame-rate conversion across both native source sections."""
import json
import subprocess

import numpy as np

from matchcut_morph.person import assemble, render, sources
from matchcut_morph.person.config import PersonEdit
from matchcut_morph.person.flowinterp import timeline
from matchcut_morph.person.keyframes import SourceGeometry


def test_24_and_60_fps_sources_write_30_fps_without_repeating_b(tmp_path, monkeypatch):
    # Each source frame has a distinct, easily decoded luminance. Both source
    # clips and the resulting movie go through the real FFmpeg encoder/decoder.
    a, b, out = (tmp_path / name for name in ("a.mp4", "b.mp4", "out.mp4"))
    for path, fps, count in ((a, 24, 25), (b, 60, 60)):
        with assemble.encoder(path, (32, 18), fps) as write:
            for i in range(count):
                write(np.full((18, 32, 3), 20 + 3 * i, np.uint8))

    geom = SourceGeometry(design_w=32, design_h=18, user_key_frame=25,
                          user_fps=24, user_fps_native=24,
                          film_key_frame=1, film_last_frame=60,
                          film_fps_native=60, film_fps_unique=60,
                          film_rows=(0, 18), film_cols_169=(0, 32),
                          film_cols_src=(0, 32), pulldown=False)
    edit = PersonEdit(fps=30, n=2, audio=False, res=(32, 18))
    timing = timeline(edit, geom)
    monkeypatch.setattr(sources, "side_frames", lambda side, path, first, last:
                        sources.native_frames(path, first, last))

    def transition(*args, on_frame, **kwargs):
        for value in (150, 160):
            on_frame(np.full((18, 32, 3), value, np.uint8))
        return {"user_last": timing.user_last, "film_next": 5}

    monkeypatch.setattr(render, "render_transition", transition)
    with assemble.encoder(out, edit.res, 30) as write:
        _, count, _ = assemble.assemble(a, b, None, edit, geom, write, lambda *_: None, film_fps=60)

    info = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=avg_frame_rate,nb_frames", "-of", "json", str(out)]))["streams"][0]
    assert info["avg_frame_rate"] == "30/1"
    # 23 A native frames at 24 fps, two transition frames, then native B
    # frames 5 through 60 at 60 fps: 29 + 2 + 28 output frames.
    assert timing.user_last == 23
    assert count == int(info["nb_frames"]) == 59
    frames = list(sources.native_frames(out, 1, count))
    b_values = np.array([frame.mean() for frame in frames[-28:]])
    assert np.all(np.diff(b_values) > 3)
    expected = 20 + 3 * np.arange(4, 60, 2)
    np.testing.assert_allclose(b_values, expected, atol=4)


def test_default_transition_length_uses_selected_output_rate():
    assert PersonEdit(fps=30).at_fps(24).n == 60
    assert PersonEdit(fps=30, n=35).at_fps(24).n == 35
    assert PersonEdit().at_fps(24).n == 48
