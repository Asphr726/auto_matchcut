"""Subject-mode continuation starts after the final sampled film frame."""
import cv2
import numpy as np
import pytest

from matchcut_morph.person import analysis, assemble, sources
from matchcut_morph.person.config import PersonEdit
from matchcut_morph.person.flowinterp import timeline
from matchcut_morph.person.keyframes import SourceGeometry


@pytest.mark.parametrize("user_fps,film_fps,n,out_fps", [
    (25, 25, 6, None),
    (23.976, 23.976, 6, None),
    (60, 23.976, 9, None),
    (25, 50, 12, None),
    (60, 60, 6, 30),
])
def test_subject_join_advances_from_actual_last_sample(monkeypatch, user_fps, film_fps, n, out_fps):
    geom = SourceGeometry(
        design_w=96, design_h=54, user_key_frame=20, user_fps=user_fps,
        film_key_frame=1, film_last_frame=30, film_fps_native=film_fps,
        film_fps_unique=film_fps, film_rows=(0, 54), film_cols_169=(0, 96),
        film_cols_src=(0, 96), pulldown=False, pulldown_scan=30,
    )
    edit = PersonEdit(align="subject", n=n, res=(96, 54), bg_blur=0, fps=out_fps, audio=False)

    def frames(path, first, last):
        for index in range(first, last + 1):
            yield np.full((54, 96, 3), index * 4 if path == "b" else 10, np.uint8)

    def masks(image):
        mask = np.zeros(image.shape[:2], np.uint8)
        cv2.ellipse(mask, (48, 25), (15, 18), 0, 0, 360, 1, -1)
        return mask, mask

    monkeypatch.setattr(sources, "native_frames", frames)
    monkeypatch.setattr(analysis, "subject_masks", masks)
    output = []
    meta, _, _ = assemble.assemble("a", "b", None, edit, geom, output.append,
                                   lambda *_: None, film_fps=film_fps)
    timing = timeline(edit, geom)
    last_sample = int(np.rint(timing.Tf[-1] * film_fps))
    cadence_sample = int(np.rint((timing.Tf[-1] + 1 / edit.output_fps(user_fps)) * film_fps))
    next_sample = max(last_sample + 1, cadence_sample)
    # Source colors encode their one-based native frame number.
    last = output[meta["output_user_frames"] + n - 1][27, 48, 0]
    first = output[meta["output_user_frames"] + n][27, 48, 0]
    assert last == (last_sample + 1) * 4
    assert first == (next_sample + 1) * 4
    assert meta["film_next"] == next_sample + 1
    assert first > last
