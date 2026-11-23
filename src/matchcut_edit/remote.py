"""Run model feature extraction on the GPU server and fetch the cached ``.npz``.

The laptop only does light OpenCV/numpy work; DINOv2 and BiRefNet run remotely.

Environment variables (defaults match our lab setup):
  MATCHCUT_REMOTE_HOST  ssh alias              (thu_4090_5)
  MATCHCUT_REMOTE_DIR   remote work directory   (/data1/zzy/matchcut)
  MATCHCUT_REMOTE_GPUS  CUDA_VISIBLE_DEVICES    (6)  -- never more than 2 GPUs
  MATCHCUT_REMOTE_HF_ENDPOINT  Hugging Face endpoint on the server (https://hf-mirror.com;
                               huggingface.co is not reachable from our server)
"""
from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path

from .extract import feature_name, file_digest, group_digest

SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4"]
RSYNC_SSH = "ssh " + " ".join(SSH_OPTS)
TIMEOUT_S = int(os.environ.get("MATCHCUT_REMOTE_TIMEOUT", "3600"))

PKG_DIR = Path(__file__).resolve().parent


def _cfg():
    host = os.environ.get("MATCHCUT_REMOTE_HOST", "thu_4090_5")
    rdir = os.environ.get("MATCHCUT_REMOTE_DIR", "/data1/zzy/matchcut")
    gpus = os.environ.get("MATCHCUT_REMOTE_GPUS", "6")
    hf = os.environ.get("MATCHCUT_REMOTE_HF_ENDPOINT", "https://hf-mirror.com")
    if len([g for g in gpus.split(",") if g.strip()]) > 2:
        raise ValueError("at most 2 GPUs may be used on the shared server")
    return host, rdir, gpus, hf


def _run(cmd: list[str], **kw):
    if cmd[0] == "ssh":
        cmd = ["ssh", *SSH_OPTS, *cmd[1:]]
    elif cmd[0] == "rsync":
        cmd = ["rsync", "-e", RSYNC_SSH, *cmd[1:]]
    print("[remote] $", " ".join(shlex.quote(c) for c in cmd), flush=True)
    subprocess.run(cmd, check=True, timeout=TIMEOUT_S, **kw)


def ensure_features(clips: list[str], cache_dir: str, fps: float = 24, width: int = 320, pca_dim: int = 128,
                    saliency: bool = True) -> dict[str, Path]:
    """Return {clip: local npz path}; runs the remote job only if something is missing."""
    group = group_digest(clips)
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    want = {c: cache / feature_name(c, group, fps, width, pca_dim) for c in clips}
    if all(p.exists() for p in want.values()):
        return want
    host, rdir, gpus, hf = _cfg()
    q = shlex.quote
    _run(["ssh", host, f"mkdir -p {q(rdir + '/code/matchcut_edit')} {q(rdir + '/clips')} {q(rdir + '/features')}"])
    _run(["rsync", "-a", "--delete", "--exclude", "__pycache__", f"{PKG_DIR}/", f"{host}:{rdir}/code/matchcut_edit/"])
    remote_clips = []
    for c in clips:
        rname = f"{file_digest(c)}{Path(c).suffix}"  # content-addressed, ASCII-safe, collision-free
        _run(["rsync", "-a", os.path.abspath(c), f"{host}:{rdir}/clips/{rname}"])
        remote_clips.append(f"{rdir}/clips/{rname}")
    args = " ".join(q(rc) for rc in remote_clips)
    extra = "" if saliency else " --no-saliency"
    offline = os.environ.get("MATCHCUT_HF_OFFLINE", "1")
    remote_cmd = (f"cd {q(rdir)} && export HF_HOME={q(rdir + '/hf_cache')} HF_ENDPOINT={q(hf)} HF_HUB_OFFLINE={q(offline)} "
                  f"PYTHONPATH={q(rdir + '/code')} CUDA_VISIBLE_DEVICES={q(gpus)} "
                  f"&& .venv/bin/python -m matchcut_edit.extract --out {q(rdir + '/features')} --fps {fps:g} --width {width} "
                  f"--pca-dim {pca_dim}{extra} {args}")
    _run(["ssh", host, remote_cmd])
    # remote names are derived from content digests, identical to the local ones
    for c, p in want.items():
        _run(["rsync", "-a", f"{host}:{rdir}/features/{p.name}", str(p)])
    return want
