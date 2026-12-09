from __future__ import annotations

import json
import pathlib
import subprocess
import sys


def test_runtime_integrity_cli_records_all_module_failures(tmp_path):
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    script = (
        repo_root
        / "wm4vla_rlinf"
        / "scripts"
        / "check_runtime_integrity.py"
    )
    output = tmp_path / "integrity.json"

    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--modules",
            "json,definitely_missing_wm4vla_module",
            "--output",
            str(output),
            "--timeout",
            "5",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    report = json.loads(output.read_text())
    assert report["ok"] is False
    assert report["python"] == sys.executable
    assert report["checks"][0]["module"] == "json"
    assert report["checks"][0]["ok"] is True
    assert report["checks"][1]["module"] == "definitely_missing_wm4vla_module"
    assert report["checks"][1]["ok"] is False
    assert "ModuleNotFoundError" in report["checks"][1]["stderr"]

