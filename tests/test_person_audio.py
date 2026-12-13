"""Synthetic source tones exercise the actual AAC mux and its sample timeline."""
import subprocess
import wave
import json

import numpy as np
import pytest

from matchcut_morph import media
from matchcut_morph.person import audio
from matchcut_morph.person.assemble import encoder
from matchcut_morph.person.audio import crossfade_window, mux_audio
from matchcut_morph.person.config import PersonEdit


def _tone(t, frequency):
    # A changing envelope makes a wrong source offset observable as well as phase.
    return .12 * (1 + .25 * np.sin(2 * np.pi * .7 * t)) * np.sin(2 * np.pi * frequency * t)


def _source(path, frequency, rate, audio_delay=0, *, audio_duration=4, audio_codec="pcm_s16le"):
    command = [media.ffmpeg_exe(), "-v", "error", "-y", "-f", "lavfi", "-i",
               "color=s=16x16:r=30:d=4"]
    if frequency is not None:
        wav = path.with_suffix(".wav")
        signal = (_tone(np.arange(round(audio_duration * rate)) / rate, frequency) * 32767).astype("<i2")
        with wave.open(str(wav), "wb") as file:
            file.setnchannels(1)
            file.setsampwidth(2)
            file.setframerate(rate)
            file.writeframes(signal.tobytes())
        command += ["-itsoffset", str(audio_delay), "-i", str(wav), "-c:a", audio_codec]
    subprocess.run([*command, "-c:v", "libx264", "-preset", "ultrafast",
                    "-avoid_negative_ts", "disabled", str(path)], check=True)


def _decode(path, rate):
    data = subprocess.check_output([media.ffmpeg_exe(), "-v", "error", "-i", str(path),
                                    "-map", "0:a:0", "-ar", str(rate), "-ac", "2",
                                    "-f", "f32le", "-"])
    return np.frombuffer(data, "<f4").reshape(-1, 2)


@pytest.mark.parametrize("audio_delay", [0, .3])
@pytest.mark.parametrize("frequencies,rates,b_offset", [
    ((431, 773), (44100, 44100), -1.1),  # matching sample rates are retained
    ((431, 773), (44100, 48000), -1.75),  # B begins inside the head crossfade
    ((None, 773), (44100, 44100), -1.75),
    ((431, None), (44100, 44100), -1.1),
    ((431, 773), (48000, 48000), .37),   # positive trim and silence at B's end
])
def test_normal_speed_alignment_fade_and_padding(tmp_path, frequencies, rates, b_offset, audio_delay):
    a, b, movie = (tmp_path / name for name in ("a.mkv", "b.mkv", "morph.mp4"))
    for path, frequency, rate, delay in zip((a, b), frequencies, rates, (0, audio_delay)):
        _source(path, frequency, rate, delay)
    edit = PersonEdit(n=60, head=(.25, .5), res=(16, 16))
    with encoder(movie, edit.res, 30) as write:
        for _ in range(150):
            write(np.zeros((16, 16, 3), np.uint8))
    meta = dict(transition_start=1., a_audio_offset=.1, b_audio_offset=b_offset)
    report = mux_audio(movie, a, b, meta, edit, 150, 30)
    rate = rates[0] if all(frequencies) and rates[0] == rates[1] else 48000
    assert report["written"] and report["sample_rate"] == rate
    assert [source["side"] for source in report["sources"]] == [
        side for side, frequency in zip(("A", "B"), frequencies) if frequency is not None]
    start, end = crossfade_window(meta, edit, 30)
    assert (start + end) / 2 == pytest.approx(1 + .375 * 59 / 30)
    assert end - start == pytest.approx(.5)
    actual = _decode(movie, rate)[:5 * rate]
    assert len(actual) == 5 * rate
    t = np.arange(len(actual)) / rate
    phase = np.clip((t - start) / .5, 0, 1) * np.pi / 2
    expected = np.zeros_like(t)
    for frequency, offset, gain in zip(frequencies, (.1, b_offset - audio_delay),
                                      (np.cos(phase), np.sin(phase))):
        if frequency is not None:
            source_t = t + offset
            expected += np.where((source_t >= 0) & (source_t < 4),
                                 _tone(source_t, frequency) * gain, 0) / np.sqrt(2)
    # FFmpeg's mono -> stereo uses -3 dB per channel. Compare samples directly:
    # a timing error as small as a video frame causes a large phase error.
    assert np.sqrt(np.mean((actual[:, 0] - expected) ** 2)) < .002
    assert np.sqrt(np.mean((actual[:, 1] - expected) ** 2)) < .002
    # Verify the pure source sections independently of the mixed interval.
    for region in (t < 1, t > 3):
        assert np.sqrt(np.mean((actual[region, 0] - expected[region]) ** 2)) < .002
    if b_offset == -1.75 and frequencies[0] is None:
        assert np.max(np.abs(actual[t < 1.74])) < 1e-4


def test_source_timing_without_system_ffprobe(tmp_path, monkeypatch):
    source = tmp_path / "delayed.mkv"
    _source(source, 431, 44100, .3)

    def unavailable(*args, **kwargs):
        raise FileNotFoundError("ffprobe")

    monkeypatch.setattr(audio.subprocess, "check_output", unavailable)
    rate, origin = audio._source_audio(source)
    assert rate == 44100 and origin == pytest.approx(-.3, abs=1 / rate)


def _blank_movie(path, seconds=2):
    with encoder(path, (16, 16), 30) as write:
        for _ in range(seconds * 30):
            write(np.zeros((16, 16, 3), np.uint8))


@pytest.mark.parametrize("side", ["A", "B", "both"])
def test_exhausted_initial_trim_contributes_silence(tmp_path, side):
    a, b, movie = (tmp_path / name for name in ("a.mkv", "b.mkv", "morph.mp4"))
    _source(a, 431 if side in ("A", "both") else None, 48000, audio_duration=.1)
    _source(b, 773 if side in ("B", "both") else None, 48000, audio_duration=.1)
    _blank_movie(movie)
    report = mux_audio(movie, a, b, dict(transition_start=0, a_audio_offset=.5, b_audio_offset=.5),
                       PersonEdit(n=60), 60, 30)
    actual = _decode(movie, 48000)[:96000]
    assert report["written"] and len(actual) == 96000
    assert np.isfinite(actual).all() and np.max(np.abs(actual)) < 1e-5


def test_aac_matroska_origin_uses_decoded_samples(tmp_path):
    a, b, movie = (tmp_path / name for name in ("a.mkv", "b.mkv", "morph.mp4"))
    _source(a, 431, 48000, audio_codec="aac")
    _source(b, None, 48000)
    streams = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_streams", "-of", "json", str(a)]))["streams"]
    video_start = float(next(s for s in streams if s["codec_type"] == "video")["start_time"])
    audio_start = float(next(s for s in streams if s["codec_type"] == "audio")["start_time"])
    assert video_start - audio_start > .02  # AAC encoder priming in container metadata.
    rate, origin = audio._source_audio(a)
    assert rate == 48000 and origin == pytest.approx(0, abs=1 / rate)
    _blank_movie(movie)
    report = mux_audio(movie, a, b, dict(transition_start=3, a_audio_offset=0, b_audio_offset=0),
                       PersonEdit(n=60), 60, 30)
    assert report["sources"][0]["video_origin_in_audio"] == pytest.approx(0, abs=1 / rate)
    # Compare decoded samples directly, independently of stream start_time.
    source = _decode(a, rate)[:rate, 0]
    actual = _decode(movie, rate)[:rate, 0]
    assert np.sqrt(np.mean((actual - source) ** 2)) < .002


def test_192khz_inputs_resample_to_supported_aac_rate(tmp_path):
    a, b, movie = (tmp_path / name for name in ("a.mkv", "b.mkv", "morph.mp4"))
    _source(a, 431, 192000)
    _source(b, 773, 192000)
    _blank_movie(movie)
    report = mux_audio(movie, a, b, dict(transition_start=0, a_audio_offset=0, b_audio_offset=0),
                       PersonEdit(n=60), 60, 30)
    assert report["written"] and report["sample_rate"] == 48000
    assert all(s["sample_rate"] == 192000 for s in report["sources"])
    track = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "a:0", "-show_streams", "-of", "json",
        str(movie)]))["streams"][0]
    assert track["codec_name"] == "aac" and track["sample_rate"] == "48000" and track["channels"] == 2
    actual = _decode(movie, 48000)[:96000]
    assert len(actual) == 96000 and np.isfinite(actual).all() and np.std(actual) > .01


@pytest.mark.parametrize("enabled", [False, True])
def test_silent_output_without_available_audio(tmp_path, enabled):
    source = tmp_path / "silent.mkv"
    _source(source, None, 48000)
    movie = tmp_path / "untouched.mp4"
    movie.write_bytes(b"no mux needed")
    report = mux_audio(movie, source, source,
                       dict(transition_start=1, a_audio_offset=0, b_audio_offset=-1),
                       PersonEdit(n=60, audio=enabled), 150, 30)
    assert not report["written"] and not report["sources"]
    assert report["reason"] == ("no input audio streams" if enabled else "disabled")
    assert movie.read_bytes() == b"no mux needed"
