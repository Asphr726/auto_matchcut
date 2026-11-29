"""Audio: A's ambience forward only (never reversed), B frame-aligned from t=0 --
band-limited and quieter like a phone speaker while in the phone, opening up to
full range during the push-in."""
from __future__ import annotations

import subprocess

from .. import media
from .config import PortalConfig


def mux(silent_video: str, cfg: PortalConfig, timeline, out_path: str) -> None:
    fps = cfg.fps
    n_phone = sum(1 for f in timeline if f.phase == "phone")
    n_push = sum(1 for f in timeline if f.phase == "push")
    t1 = n_phone / fps
    t2 = (n_phone + n_push) / fps
    dur = len(timeline) / fps
    b_off = cfg.b_start / fps
    lo, hi = cfg.phone_band_hz
    g = 10 ** (cfg.phone_gain_db / 20)
    has_a = media.probe(cfg.a).has_audio
    has_b = media.probe(cfg.b).has_audio
    if not (has_a or has_b):
        subprocess.run([media.ffmpeg_exe(), "-v", "error", "-y", "-i", silent_video, "-c", "copy", out_path], check=True)
        return
    # phone envelope: 1 until t1, linear to 0 at t2; full = 1 - phone
    env_p = f"if(lt(t,{t1:.4f}),1,if(gt(t,{t2:.4f}),0,({t2:.4f}-t)/{t2 - t1:.4f}))"
    env_f = f"1-({env_p})"
    chains, labels = [], []
    inputs = ["-i", silent_video]
    k = 1
    if has_a:
        inputs += ["-i", cfg.a]
        a_end = min(media.probe(cfg.a).duration, t2)
        fade = min(cfg.a_audio_fade_s, a_end)
        chains.append(f"[{k}:a]aresample=48000,atrim=0:{a_end:.4f},asetpts=PTS-STARTPTS,"
                      f"afade=t=out:st={a_end - fade:.4f}:d={fade:.4f},apad[aa]")
        labels.append("[aa]")
        k += 1
    if has_b:
        inputs += ["-i", cfg.b]
        chains.append(f"[{k}:a]aresample=48000,atrim=start={b_off:.4f},asetpts=PTS-STARTPTS,asplit=2[b1][b2]")
        chains.append(f"[b1]highpass=f={lo},lowpass=f={hi},volume={g:.4f},volume='{env_p}':eval=frame[bp]")
        chains.append(f"[b2]volume='{env_f}':eval=frame[bf]")
        labels += ["[bp]", "[bf]"]
    chains.append(f"{''.join(labels)}amix=inputs={len(labels)}:normalize=0:duration=longest,"
                  f"atrim=0:{dur:.4f}[aout]")
    cmd = [media.ffmpeg_exe(), "-v", "error", "-y", *inputs, "-filter_complex", ";".join(chains),
           "-map", "0:v", "-map", "[aout]", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
           "-t", f"{dur:.4f}", "-movflags", "+faststart", out_path]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise media.MediaError(f"audio mux failed: {r.stderr[-2000:]}")
