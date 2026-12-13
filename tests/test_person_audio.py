"""Synthetic source tones exercise the actual AAC mux and its sample timeline."""
import subprocess
import wave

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


def _source(path, frequency, rate, audio_delay=0):
    command = [media.ffmpeg_exe(), "-v", "error", "-y", "-f", "lavfi", "-i",
               "color=s=16x16:r=30:d=4"]
    if frequency is not None:
        wav = path.with_suffix(".wav")
        signal = (_tone(np.arange(4 * rate) / rate, frequency) * 32767).astype("<i2")
        with wave.open(str(wav), "wb") as file:
            file.setnchannels(1)
            file.setsampwidth(2)
            file.setframerate(rate)
            file.writeframes(signal.tobytes())
        command += ["-itsoffset", str(audio_delay), "-i", str(wav), "-c:a", "pcm_s16le"]
    subprocess.run([*command, "-c:v", "libx264", "-preset", "ultrafast", str(path)], check=True)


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
