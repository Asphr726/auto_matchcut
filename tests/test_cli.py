"""Person transition command line."""
import pytest

from matchcut_morph.cli import main
from matchcut_morph.person import pipeline


@pytest.mark.parametrize("extra, message", [
    (["--set", "unknown=1"], "unknown PersonEdit keys"),
    (["--set", "fixtures_align_pts=a.json"], "must be provided together"),
    (["--set", "n=wrong"], "n must be an integer"),
    (["--set", "fps=0"], "fps"),
    (["--set", "fps=-1"], "fps"),
    (["--set", "fps=true"], "fps"),
    (["--set", "fps=NaN"], "fps"),
    (["--set", "audio=1"], "audio"),
    (["--set", "cam=[1,0]"], "cam must be an increasing pair"),
    (["--set", "glasses_fade=[1,0]"], "glasses_fade must be an increasing pair"),
    (["--set", "bg_blur_in=[1,0]"], "bg_blur_in must be an increasing pair"),
    (["--set", "bg_blur_out=null"], "bg_blur_in"),
    (["--set", "bad"], "--set expects KEY=VALUE"),
])
def test_person_cli_rejects_invalid_arguments(extra, message, capsys):
    assert main(["-a", "a.mp4", "-b", "b.mp4", "-o", "out", *extra]) == 2
    assert message in capsys.readouterr().err


def test_help_excludes_removed_options_and_terms(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out.lower()
    for term in ("--pipeline", "--mute", "--sam2", "--face", "--mask-", "--mask-seq-",
                 "--frame-", "--time-", "--variants", "--background", "--duration",
                 "--pre-a", "--post-b", "--max-push-in", "--config", "--inspect",
                 "mute", "sam2", "pipeline"):
        assert term not in help_text
    assert "--set" in help_text
    assert "--preset" in help_text
    assert all(preset in help_text for preset in ("person_global", "person_reference", "person_front"))


def test_fps_and_audio_overrides(monkeypatch):
    seen = []
    monkeypatch.setattr(pipeline, "render_film", lambda *args, **kwargs: seen.append(args[3]))
    args = ["-a", "a", "-b", "b", "-o", "out"]
    assert main(args + ["--set", "fps=30", "--set", "audio=false"]) == 0
    assert main(args + ["--set", "fps=null", "--set", "audio=true"]) == 0
    assert (seen[0].fps, seen[0].audio) == (30, False)
    assert (seen[1].fps, seen[1].audio) == (None, True)


def test_glasses_fade_override(monkeypatch):
    seen = []
    monkeypatch.setattr(pipeline, "render_film", lambda *args, **kwargs: seen.append(args[3]))
    args = ["-a", "a", "-b", "b", "-o", "out"]
    assert main(args + ["--set", "glasses_fade=null"]) == 0
    assert main(args + ["--preset", "person_reference", "--set", "glasses_fade=[0.1,0.4]"]) == 0
    assert seen[0].glasses_fade is None
    assert seen[1].glasses_fade == (0.1, 0.4)


def test_background_blur_interval_overrides(monkeypatch):
    seen = []
    monkeypatch.setattr(pipeline, "render_film", lambda *args, **kwargs: seen.append(args[3]))
    args = ["-a", "a", "-b", "b", "-o", "out", "--preset", "person_global"]
    assert main(args + ["--set", "bg_blur_in=null", "--set", "bg_blur_out=null"]) == 0
    assert main(args + ["--set", "bg_blur_in=[0.1,0.2]", "--set", "bg_blur_out=[0.7,0.8]"]) == 0
    assert seen[0].bg_blur_in is None and seen[0].bg_blur_out is None
    assert seen[1].bg_blur_in == (0.1, 0.2) and seen[1].bg_blur_out == (0.7, 0.8)


@pytest.mark.parametrize("flag", ["--pipeline", "--mute", "--sam2", "--face", "--mask-a", "--variants"])
def test_removed_options_rejected(flag):
    with pytest.raises(SystemExit) as exc:
        main(["-a", "a", "-b", "b", "-o", "out", flag])
    assert exc.value.code == 2


def test_person_cli_routes_and_front_defaults(monkeypatch):
    seen = []
    monkeypatch.setattr(pipeline, "render_film", lambda *args, **kwargs: (seen.append((args, kwargs)) or 443))
    assert main(["-a", "a", "-b", "b", "-o", "out", "--preset", "person_global", "--set", "bg_mode=front",
                 "--set", "fixtures_align_pts=points.json", "--set", "fixtures_seg_dir=seg"]) == 0
    args, kwargs = seen[0]
    assert args[:3] == ("a", "b", "out")
    assert args[3].bg_mode == "front" and args[3].bg is None and args[3].bg_blur == 0
    assert args[3].bg_blur_in is None and args[3].bg_blur_out is None
    assert kwargs == {"fixtures_align_pts": "points.json", "fixtures_seg_dir": "seg"}


def test_person_analysis_error(monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise pipeline.analysis.AnalysisError("Side B, frame 1: no face detected")

    monkeypatch.setattr(pipeline, "render_film", fail)
    assert main(["-a", "a", "-b", "b", "-o", "out"]) == 2
    assert "Side B, frame 1: no face detected" in capsys.readouterr().err
