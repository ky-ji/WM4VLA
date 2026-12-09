from __future__ import annotations

import os
import pathlib
import subprocess
import sys


def test_subprocess_adapter_does_not_import_torch(tmp_path):
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    src_root = repo_root / "wm4vla_rlinf" / "src"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(src_root), env.get("PYTHONPATH", "")]
    )
    code = "\n".join(
        [
            "import sys",
            "class BlockTorch:",
            "    def find_spec(self, fullname, path=None, target=None):",
            "        if fullname == 'torch' or fullname.startswith('torch.'):",
            "            raise RuntimeError('torch import is forbidden in policy env')",
            "        return None",
            "sys.meta_path.insert(0, BlockTorch())",
            "from wm4vla_rlinf.adapters import SubprocessMetaWorldWorldModel",
            "print(SubprocessMetaWorldWorldModel.__name__)",
        ]
    )

    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        cwd=tmp_path,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "SubprocessMetaWorldWorldModel"

