"""Command line on a synthetic pair."""
import json

import pytest

from matchcut_morph import media
from matchcut_morph.cli import main
from matchcut_morph.person import pipeline

from . import synthetic as S


def test_cli_flags_config_and_errors(tmp_path):
    cfg = S.write_pair(str(tmp_path / "in"), "cup", "moon", n_a=40, n_b=60, anchor_b=30, size=(320, 180),
                       pair_id="cli")
    out = tmp_path / "o"
    assert main(["--pipeline", "object", "-a", cfg["video_a"], "--mask-a", cfg["mask_a"], "-b", cfg["video_b"], "--mask-b", cfg["mask_b"],
                 "--time-b", str(cfg["anchor_time_b_s"]), "-o", str(out), "--background", "snap",
                 "--set", "plate_window_s=0.5"]) == 0
    rep = json.loads((out / "report.json").read_text())
    assert rep["variants"]["morph"]["rendered_as"].endswith("snap")
    assert media.probe_output(str(out / "morph.mp4"))["n_frames"] == 40 + 60 - 31     # all of A, rest of B
    assert not (out / "full_dissolve.mp4").exists()                                     # extra versions on request

    p = tmp_path / "pair.json"
    p.write_text(json.dumps(cfg))
    assert main(["--pipeline", "object", "--config", str(p), "--inspect"]) == 0
    assert main(["--pipeline", "object", "--config", str(p), "--frame-b", "30", "--inspect"]) == 0
    assert main(["--pipeline", "object", "--config", str(p), "-o", str(tmp_path / "x"), "--set", "bogus=1"]) == 2
    assert main(["--pipeline", "object", "--config", str(p), "-o", str(tmp_path / "x"), "--variants", "nope"]) == 2
    assert main(["--pipeline", "object", "-a", cfg["video_a"], "-b", cfg["video_b"], "-o", str(tmp_path / "x")]) == 2


@pytest.mark.parametrize("extra, message", [
    (["--set", "unknown=1"], "unknown PersonEdit keys"),
    (["--set", "fixtures_align_pts=a.json"], "must be provided together"),
    (["--set", "n=wrong"], "n must be an integer"),
    (["--set", "cam=[1,0]"], "cam must be an increasing pair"),
    (["--mask-a", "a.png"], "--mask-a is only available"),
    (["--face"], "--face is only available"),
    (["--variants", ""], "--variants is only available"),
])
def test_person_cli_rejects_invalid_arguments(extra, message, capsys):
    assert main(["-a", "a.mp4", "-b", "b.mp4", "-o", "out", *extra]) == 2
    assert message in capsys.readouterr().err


def test_person_cli_routes_and_front_defaults(monkeypatch):
    seen = []
    monkeypatch.setattr(pipeline, "render_film", lambda *args, **kwargs: (seen.append((args, kwargs)) or 443))
    assert main(["-a", "a", "-b", "b", "-o", "out", "--set", "bg_mode=front",
                 "--set", "fixtures_align_pts=points.json", "--set", "fixtures_seg_dir=seg"]) == 0
    args, kwargs = seen[0]
    assert args[:3] == ("a", "b", "out")
    assert args[3].bg_mode == "front" and args[3].bg is None and args[3].bg_blur == 0
    assert kwargs == {"fixtures_align_pts": "points.json", "fixtures_seg_dir": "seg"}


def test_person_analysis_error(monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise pipeline.analysis.AnalysisError("Side B, frame 1: no face detected")

    monkeypatch.setattr(pipeline, "render_film", fail)
    assert main(["--pipeline", "person", "-a", "a", "-b", "b", "-o", "out"]) == 2
    assert "Side B, frame 1: no face detected" in capsys.readouterr().err
