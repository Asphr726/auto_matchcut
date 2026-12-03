"""The job runner used by the optional model steps (no model needed for this test)."""
import json

import pytest

from matchcut_morph import backend


def test_local_job_runs_script_with_inputs(tmp_path, monkeypatch):
    monkeypatch.delenv("MATCHCUT_REMOTE_HOST", raising=False)
    script = backend.PKG_DIR / "_echo_job.py"
    script.write_text("import json, sys\nd = open(sys.argv[1]).read()\n"
                      "json.dump({'got': d}, open(sys.argv[2], 'w'))\n")
    try:
        inp = tmp_path / "in.txt"
        inp.write_text("hello")
        res = backend.run_job("_echo_job.py", ["in.txt", "out.json"], [inp], ["out.json"], tmp_path / "dest", "k1")
        assert json.loads(res["out.json"].read_text()) == {"got": "hello"}
        with pytest.raises(backend.BackendError):
            backend.run_job("_echo_job.py", ["missing.txt", "out.json"], [], ["out.json"], tmp_path / "dest", "k2")
    finally:
        script.unlink()
