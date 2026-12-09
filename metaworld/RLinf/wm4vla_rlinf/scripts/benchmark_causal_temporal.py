#!/usr/bin/env python3
"""Run causal action and delay diagnostics for a WM4VLA adapter."""

from __future__ import annotations

import argparse
import importlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from wm4vla_rlinf.benchmarks import (
    BenchmarkSample,
    run_causal_temporal_benchmark,
)


def _load_class(class_path: str) -> type[Any]:
    module_name, separator, attribute = class_path.rpartition(".")
    if not separator:
        raise ValueError("--adapter-class must be a dotted Python path.")
    cls = getattr(importlib.import_module(module_name), attribute)
    if not callable(cls):
        raise TypeError(f"{class_path!r} is not callable.")
    return cls


def _load_array(value: Any, base_dir: Path, *, image: bool) -> np.ndarray:
    if not isinstance(value, str):
        return np.asarray(value)
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False)
    if not image:
        raise ValueError(f"Action arrays must use .npy files, got {path}")
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def _load_samples(manifest_path: Path) -> list[BenchmarkSample]:
    samples = []
    for line_number, line in enumerate(manifest_path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        try:
            sample = BenchmarkSample(
                sample_id=str(item["sample_id"]),
                condition_image=_load_array(
                    item["condition_image"], manifest_path.parent, image=True
                ),
                target_image=_load_array(
                    item["target_image"], manifest_path.parent, image=True
                ),
                actions=_load_array(item["actions"], manifest_path.parent, image=False),
                delay=int(item["delay"]),
                task_description=str(item.get("task_description", "")),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid benchmark manifest entry at line {line_number}: {exc}"
            ) from exc
        samples.append(sample)
    if not samples:
        raise ValueError(f"Benchmark manifest is empty: {manifest_path}")
    return samples


def _parse_int_tuple(value: str) -> tuple[int, ...]:
    return tuple(int(part.strip()) for part in value.split(",") if part.strip())


def _parse_str_tuple(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in value.split(",") if part.strip())


def _standard_json(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            return "nan"
        return "inf" if value > 0 else "-inf"
    if isinstance(value, dict):
        return {str(key): _standard_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_standard_json(item) for item in value]
    if isinstance(value, np.generic):
        return _standard_json(value.item())
    return value


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(content)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-class", required=True)
    parser.add_argument("--adapter-kwargs-json", default="{}")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--counterfactuals", default="zero,shuffle")
    parser.add_argument("--delay-offsets", default="-1,0,1")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    adapter_kwargs = json.loads(args.adapter_kwargs_json)
    if not isinstance(adapter_kwargs, dict):
        raise TypeError("--adapter-kwargs-json must decode to an object.")
    samples = _load_samples(args.manifest)
    adapter = _load_class(args.adapter_class)(**adapter_kwargs)
    report = run_causal_temporal_benchmark(
        adapter=adapter,
        samples=samples,
        counterfactuals=_parse_str_tuple(args.counterfactuals),
        delay_offsets=_parse_int_tuple(args.delay_offsets),
        seed=args.seed,
    )

    summary = _standard_json(report.summary)
    records = [_standard_json(record) for record in report.records]
    _atomic_write(
        args.summary,
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
    )
    _atomic_write(
        args.records,
        "".join(
            json.dumps(record, sort_keys=True, allow_nan=False) + "\n"
            for record in records
        ),
    )
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
