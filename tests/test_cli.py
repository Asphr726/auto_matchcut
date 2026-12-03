"""Command line on a synthetic pair."""
import json

from matchcut_morph import media
from matchcut_morph.cli import main

from . import synthetic as S


def test_cli_flags_config_and_errors(tmp_path):
    cfg = S.write_pair(str(tmp_path / "in"), "cup", "moon", n_a=40, n_b=60, anchor_b=30, size=(320, 180),
                       pair_id="cli")
    out = tmp_path / "o"
    assert main(["-a", cfg["video_a"], "--mask-a", cfg["mask_a"], "-b", cfg["video_b"], "--mask-b", cfg["mask_b"],
                 "--time-b", str(cfg["anchor_time_b_s"]), "-o", str(out), "--background", "snap",
                 "--set", "plate_window_s=0.5"]) == 0
    rep = json.loads((out / "report.json").read_text())
    assert rep["variants"]["morph"]["rendered_as"].endswith("snap")
    assert media.probe_output(str(out / "morph.mp4"))["n_frames"] == 40 + 60 - 31     # all of A, rest of B
    assert not (out / "full_dissolve.mp4").exists()                                     # extra versions on request

    p = tmp_path / "pair.json"
    p.write_text(json.dumps(cfg))
    assert main(["--config", str(p), "--inspect"]) == 0
    assert main(["--config", str(p), "--frame-b", "30", "--inspect"]) == 0              # flag replaces the time
    assert main(["--config", str(p), "-o", str(tmp_path / "x"), "--set", "bogus=1"]) == 2
    assert main(["--config", str(p), "-o", str(tmp_path / "x"), "--variants", "nope"]) == 2
    assert main(["-a", cfg["video_a"], "-b", cfg["video_b"], "-o", str(tmp_path / "x")]) == 2  # no matched frame
