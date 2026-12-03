"""Where the two optional model steps run: face landmarks (MediaPipe) and SAM 2 mask propagation.

Both are small standalone scripts (``face_extract.py``, ``sam2_extract.py``) that read and write
files in a job folder. By default they run on this machine with the current Python (install the
``face`` / ``sam2`` extras). To run them on another machine instead (e.g. a GPU server), set:

  MATCHCUT_REMOTE_HOST         ssh host (alias from ~/.ssh/config); unset = run locally
  MATCHCUT_REMOTE_DIR          work folder on the host (default: matchcut_morph, relative to $HOME)
  MATCHCUT_REMOTE_PYTHON       Python on the host with the extras installed (default: python3)
  MATCHCUT_REMOTE_FACE_PYTHON  Python used for face landmarks (default: MATCHCUT_REMOTE_PYTHON)
  MATCHCUT_REMOTE_ENV          extra variables for the remote command,
                               e.g. "CUDA_VISIBLE_DEVICES=0 HF_HOME=/data/hf_cache"

Only the job files are copied (two small face crops, or one compressed clip window + mask).
"""
from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=4"]
TIMEOUT_S = int(os.environ.get("MATCHCUT_REMOTE_TIMEOUT", "3600"))
PKG_DIR = Path(__file__).resolve().parent


class BackendError(RuntimeError):
    pass


def remote_host() -> str | None:
    return os.environ.get("MATCHCUT_REMOTE_HOST") or None


def _run(cmd: list[str], **kw):
    if cmd[0] == "ssh":
        cmd = ["ssh", *SSH_OPTS, *cmd[1:]]
    elif cmd[0] == "rsync":
        cmd = ["rsync", "-e", "ssh " + " ".join(SSH_OPTS), *cmd[1:]]
    print("[backend] $", " ".join(shlex.quote(c) for c in cmd), flush=True)
    try:
        subprocess.run(cmd, check=True, timeout=TIMEOUT_S, **kw)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError) as e:
        raise BackendError(str(e)) from e


def run_job(script: str, args: list[str], inputs: list[Path], outputs: list[str], dest: Path,
            key: str, python_var: str = "MATCHCUT_REMOTE_PYTHON") -> dict[str, Path]:
    """Run ``python <script> <args>`` in a job folder holding ``inputs`` (referred to by file name in
    ``args``) and copy the ``outputs`` (file names) to ``dest``. Returns {name: local path}."""
    dest.mkdir(parents=True, exist_ok=True)
    src = PKG_DIR / script
    host = remote_host()
    if host is None:
        with tempfile.TemporaryDirectory() as td:
            for p in [src, *inputs]:
                shutil.copy2(p, Path(td) / Path(p).name)
            r = subprocess.run([sys.executable, script, *args], cwd=td, timeout=TIMEOUT_S,
                               capture_output=True, text=True)
            if r.returncode != 0:
                raise BackendError(f"{script} failed locally (install the extra it needs?): "
                                   f"{(r.stderr or r.stdout).strip()[-600:]}")
            for name in outputs:
                shutil.move(str(Path(td) / name), dest / name)
    else:
        q = shlex.quote
        rdir = os.environ.get("MATCHCUT_REMOTE_DIR", "matchcut_morph")
        py = os.environ.get(python_var) or os.environ.get("MATCHCUT_REMOTE_PYTHON", "python3")
        env = os.environ.get("MATCHCUT_REMOTE_ENV", "").strip()
        job = f"{rdir}/jobs/{key}"
        _run(["ssh", host, f"mkdir -p {q(job)}"])
        try:
            _run(["rsync", "-a", str(src), *[str(p) for p in inputs], f"{host}:{job}/"])
            prefix = f"env {env} " if env else ""
            _run(["ssh", host, f"cd {q(job)} && {prefix}{q(py)} {q(script)} {' '.join(q(a) for a in args)}"])
            for name in outputs:
                _run(["rsync", "-a", f"{host}:{job}/{name}", str(dest / name)])
        finally:
            try:
                _run(["ssh", host, f"rm -rf {q(job)}"])
            except BackendError:
                pass
    return {name: dest / name for name in outputs}
