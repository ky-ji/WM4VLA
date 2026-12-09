"""Crash-safe local publication of the latest-checkpoint pointer."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile


def atomic_write_latest_pointer(path: str | os.PathLike[str], checkpoint_file: str) -> None:
    """Durably replace a local pointer without exposing partial contents."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(f"{checkpoint_file}\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
        directory_descriptor = os.open(output.parent, os.O_RDONLY)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    finally:
        temporary.unlink(missing_ok=True)
