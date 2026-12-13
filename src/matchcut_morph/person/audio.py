"""Normal-speed source sound on the assembled video timeline."""
from pathlib import Path
from functools import lru_cache
import re
import subprocess
from tempfile import TemporaryDirectory

from .. import media
from .config import PersonEdit


def crossfade_window(meta: dict, edit: PersonEdit, fps: float) -> tuple[float, float]:
    """Head progress spans transition frames 0 through n-1, as in the renderer."""
    centre = meta["transition_start"] + sum(edit.head) / 2 * (edit.n - 1) / fps
    return centre - 0.25, centre + 0.25


def _source_audio(path) -> tuple[int, float]:
    """Sample rate and video origin relative to the first decoded audio sample."""
    # Container start_time may include AAC priming that the decoder discards.
    # Use the first decoded timestamps even when system ffprobe is available.
    # Probe separately: showinfo's video/SEI logging can interleave with
    # ashowinfo's first audio timestamp when both filters run in one process.
    command = [media.ffmpeg_exe(), "-hide_banner", "-nostdin", "-copyts", "-i", str(path)]
    video_result = subprocess.run([*command, "-map", "0:v:0", "-frames:v", "1",
                                   "-vf", "showinfo", "-f", "null", "-"],
                                  capture_output=True, text=True)
    audio_result = subprocess.run([*command, "-map", "0:a:0", "-frames:a", "1",
                                   "-af", "ashowinfo", "-f", "null", "-"],
                                  capture_output=True, text=True)
    match = re.search(r"Audio:.*?\b(\d+) Hz", audio_result.stderr)
    video = re.search(r"\[Parsed_showinfo_.*?\bn:\s*0\b.*?pts_time:([\d.eE+-]+)", video_result.stderr)
    audio = re.search(r"\[Parsed_ashowinfo_.*?\bn:\s*0\b.*?pts_time:([\d.eE+-]+)", audio_result.stderr)
    if video_result.returncode or audio_result.returncode or match is None or video is None or audio is None:
        raise media.MediaError(f"cannot read audio sample rate/timing from {path}")
    return int(match[1]), float(video[1]) - float(audio[1])


@lru_cache(maxsize=4)
def _aac_sample_rates(executable: str) -> frozenset[int]:
    result = subprocess.run([executable, "-hide_banner", "-h", "encoder=aac"],
                            capture_output=True, text=True)
    match = re.search(r"Supported sample rates:\s*([\d ]+)", result.stdout + result.stderr)
    if result.returncode or match is None:
        raise media.MediaError("cannot read AAC encoder sample-rate support")
    return frozenset(map(int, match[1].split()))


def mux_audio(movie: Path, video_a, video_b, meta: dict, edit: PersonEdit,
              count: int, fps: float) -> dict:
    """Mux AAC stereo without re-encoding video; absent/exhausted sound is silence.

    source time = output time + offset. A starts with its first used frame;
    B is anchored to the native frame at the continuation join, then extended
    backwards at unit speed. Delays/trims and gains operate at sample precision.
    """
    start, end = crossfade_window(meta, edit, fps)
    report = dict(written=False, sources=[], sample_rate=None,
                  crossfade_window=[start, end],
                  a_offset=meta["a_audio_offset"], b_offset=meta["b_audio_offset"],
                  reason="disabled" if not edit.audio else "no input audio streams")
    if not edit.audio:
        return report
    tracks = [(side, path, meta[f"{side.lower()}_audio_offset"])
              for side, path in (("A", video_a), ("B", video_b)) if media.probe(path).has_audio]
    if not tracks:
        return report
    timing = [_source_audio(path) for _, path, _ in tracks]
    rates = [rate for rate, _ in timing]
    supported = _aac_sample_rates(media.ffmpeg_exe())
    rate = rates[0] if len(rates) == 2 and rates[0] == rates[1] and rates[0] in supported else 48000
    samples = round(count / fps * rate)
    inputs = []
    filters = []
    labels = []
    for index, (side, path, offset) in enumerate(tracks, 1):
        inputs += ["-i", str(path)]
        # Decoders begin with the first audio sample, which may precede or
        # follow native video frame 1 (notably phone MOVs and delayed tracks).
        shift = round((offset + timing[index - 1][1]) * rate)
        align = (f"atrim=start_sample={shift},asetpts=PTS-STARTPTS" if shift >= 0 else
                 f"asetpts=PTS-STARTPTS,adelay=delays={-shift}S:all=1")
        phase = f"PI/2*clip((t-({start:.12f}))/0.5,0,1)"
        gain = f"{'cos' if side == 'A' else 'sin'}({phase})"
        # Pad while the source still has frames: trimming an entire finite
        # track before apad can leave it without a valid sample format/timeline.
        filters.append(f"[{index}:a:0]aresample={rate},aformat=channel_layouts=stereo,apad,"
                       f"{align},atrim=end_sample={samples},"
                       f"aeval=exprs='val(0)*{gain}|val(1)*{gain}':c=stereo[a{index}]")
        labels.append(f"[a{index}]")
    filters.append("".join(labels) + f"amix=inputs={len(tracks)}:normalize=0:dropout_transition=0[out]")
    with TemporaryDirectory(dir=movie.parent) as tmp:
        output = Path(tmp) / movie.name
        command = [media.ffmpeg_exe(), "-v", "error", "-nostdin", "-y", "-i", str(movie),
                   *inputs, "-filter_complex", ";".join(filters), "-map", "0:v:0", "-map", "[out]",
                   "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ac", "2", "-ar", str(rate),
                   "-t", f"{count / fps:.12f}", "-movflags", "+faststart", str(output)]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode:
            raise media.MediaError(f"ffmpeg audio mux failed: {result.stderr.strip()}")
        output.replace(movie)
    report.update(written=True, sources=[dict(side=side, path=str(path), sample_rate=source_rate,
                                             video_origin_in_audio=origin)
                                        for (side, path, _), (source_rate, origin) in zip(tracks, timing)],
                  sample_rate=rate, reason=None)
    return report
