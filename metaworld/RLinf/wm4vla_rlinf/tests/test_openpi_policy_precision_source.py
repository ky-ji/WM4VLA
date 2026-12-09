"""Source-level regression checks for OpenPI mixed-precision inference."""

from __future__ import annotations

import ast
import pathlib


def test_openpi_policy_inference_uses_cuda_bfloat16_autocast():
    """Keep the selected FP32/BF16 OpenPI weights under an autocast context."""
    rlinf_root = pathlib.Path(__file__).resolve().parents[2]
    source_path = rlinf_root / "toolkits" / "eval_scripts_openpi" / "metaworld_eval.py"
    module = ast.parse(source_path.read_text())

    autocast_blocks = []
    for node in ast.walk(module):
        if not isinstance(node, ast.With):
            continue
        for item in node.items:
            expression = item.context_expr
            if not isinstance(expression, ast.Call):
                continue
            function = expression.func
            if (
                isinstance(function, ast.Attribute)
                and isinstance(function.value, ast.Name)
                and function.value.id == "torch"
                and function.attr == "autocast"
            ):
                autocast_blocks.append(node)

    assert len(autocast_blocks) == 1
    calls = [
        node
        for node in ast.walk(autocast_blocks[0])
        if isinstance(node, ast.Call)
    ]
    assert any(
        isinstance(call.func, ast.Attribute)
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == "policy"
        and call.func.attr == "infer"
        for call in calls
    )
