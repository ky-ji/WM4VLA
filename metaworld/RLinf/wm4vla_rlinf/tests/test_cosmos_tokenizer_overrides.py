from __future__ import annotations

import ast
from collections.abc import Sequence
from pathlib import Path
from typing import Optional


def _load_resolver():
    repo_root = Path(__file__).resolve().parents[3]
    source_path = repo_root / "cosmos-predict2.5/wm4vla/inference/video2world.py"
    module = ast.parse(source_path.read_text())
    function = next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "resolve_tokenizer_overrides"
    )
    namespace = {
        "DEFAULT_LIGHTVAE_PTH": "/default/lightvae.safetensors",
        "Optional": Optional,
        "Sequence": Sequence,
    }
    exec(compile(ast.Module(body=[function], type_ignores=[]), source_path, "exec"), namespace)
    return namespace["resolve_tokenizer_overrides"]


def test_wan_tokenizer_path_uses_force_add_override():
    resolve = _load_resolver()

    backend, vae_path, opts = resolve(
        tokenizer_backend="wan2pt1",
        tokenizer_vae_pth="/models/Wan2.1_VAE.pth",
    )

    assert backend == "wan2pt1"
    assert vae_path == "/models/Wan2.1_VAE.pth"
    assert opts == [
        "tokenizer=wan2pt1_tokenizer",
        "++model.config.tokenizer.vae_pth=/models/Wan2.1_VAE.pth",
    ]


def test_lightvae_paths_use_force_add_overrides():
    resolve = _load_resolver()

    backend, vae_path, opts = resolve(
        tokenizer_backend="lightvae",
        tokenizer_vae_pth="/models/lightvae.safetensors",
        lightx2v_root="/repos/LightX2V",
    )

    assert backend == "lightvae"
    assert vae_path == "/models/lightvae.safetensors"
    assert opts == [
        "tokenizer=wan2pt1_lightvae_tokenizer",
        "++model.config.tokenizer.vae_pth=/models/lightvae.safetensors",
        "++model.config.tokenizer.lightx2v_root=/repos/LightX2V",
    ]
