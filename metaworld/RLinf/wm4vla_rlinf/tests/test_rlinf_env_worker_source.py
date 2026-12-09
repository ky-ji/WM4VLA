from __future__ import annotations

import ast
import pathlib


def test_restored_rlinf_env_worker_has_required_channel_contract():
    rlinf_root = pathlib.Path(__file__).resolve().parents[2]
    source_path = rlinf_root / "rlinf" / "workers" / "env" / "env_worker.py"

    module = ast.parse(source_path.read_text())
    env_worker = next(
        node
        for node in module.body
        if isinstance(node, ast.ClassDef) and node.name == "EnvWorker"
    )
    methods = {
        node.name for node in env_worker.body if isinstance(node, ast.FunctionDef)
    }

    assert {"recv_chunk_actions", "send_env_batch", "finish_rollout"} <= methods

