#!/usr/bin/env python
"""Launch official GR00T N1.6 fine-tuning with training-time RTC enabled."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RTC_SRC = REPO_ROOT / "rtc" / "src"


def main() -> None:
    """Install the RTC action-head patch, then delegate to GR00T's launcher."""
    for path in (REPO_ROOT, RTC_SRC):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

    from rlinf_rtc.gr00t_n16_training import (
        patch_gr00t_explicit_resume,
        patch_gr00t_training_scheduler,
        patch_gr00t_training_time_rtc,
    )

    from toolkits.lerobot.gr00t_n16_inline_images import install_inline_image_loader
    from toolkits.lerobot.gr00t_n16_wm4vla_images import (
        get_wm4vla_image_manifest_from_env,
    )

    patch_gr00t_training_time_rtc()
    patch_gr00t_training_scheduler()
    patch_gr00t_explicit_resume()
    manifest = get_wm4vla_image_manifest_from_env()
    if manifest is not None:
        print(
            "Enabled GR00T WM4VLA image replacement: "
            f"records={len(manifest.records)}, "
            f"fallback_to_real={manifest.fallback_to_real}"
        )
    install_inline_image_loader()
    runpy.run_module("gr00t.experiment.launch_finetune", run_name="__main__")


if __name__ == "__main__":
    main()
