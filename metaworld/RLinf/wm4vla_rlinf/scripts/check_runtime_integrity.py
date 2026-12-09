#!/usr/bin/env python3
"""Fail fast when a shared Python environment contains partial packages."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


_PROFILES = {
    "core": (
        "numpy",
        "PIL",
    ),
    "cosmos": (
        "numpy",
        "pandas",
        "pyarrow",
        "torch",
        "torchvision",
        "av",
        "boto3",
        "multistorageclient",
        "cosmos_predict2._src.predict2.inference.video2world",
        "wm4vla.inference.video2world",
    ),
    "rlinf": (
        "numpy",
        "torch",
        "omegaconf",
        "transformers",
        "optree",
        "metaworld",
        "rlinf.workers.env.env_worker",
        "wm4vla_rlinf.workers.wm4vla_eval_env_worker",
    ),
}


def _check_module(module: str, timeout: float) -> dict[str, object]:
    code = (
        "import importlib; "
        f"module = importlib.import_module({module!r}); "
        "print(getattr(module, '__file__', '<namespace>'))"
    )
    start = time.perf_counter()
    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return {
            "module": module,
            "ok": result.returncode == 0,
            "returncode": result.returncode,
            "duration_ms": round((time.perf_counter() - start) * 1000.0, 2),
            "stdout": result.stdout[-4000:],
            "stderr": result.stderr[-4000:],
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "module": module,
            "ok": False,
            "returncode": None,
            "duration_ms": round((time.perf_counter() - start) * 1000.0, 2),
            "stdout": (exc.stdout or "")[-4000:],
            "stderr": f"TimeoutExpired: import exceeded {timeout} seconds",
        }


def _atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=sorted(_PROFILES), default="core")
    parser.add_argument(
        "--modules",
        default=None,
        help="Comma-separated modules; overrides --profile.",
    )
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.timeout <= 0:
        raise ValueError("--timeout must be positive")
    if args.modules is None:
        modules = _PROFILES[args.profile]
    else:
        modules = tuple(
            part.strip() for part in args.modules.split(",") if part.strip()
        )
        if not modules:
            raise ValueError("--modules must contain at least one module")

    checks = [_check_module(module, args.timeout) for module in modules]
    report = {
        "ok": all(bool(check["ok"]) for check in checks),
        "profile": args.profile if args.modules is None else "custom",
        "python": sys.executable,
        "python_version": sys.version,
        "checks": checks,
    }
    _atomic_json(args.output, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    raise SystemExit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
