#!/usr/bin/env python
# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Launch official N1.6 fine-tuning with RLinf's inline-image loader."""

import runpy
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from toolkits.lerobot.gr00t_n16_inline_images import install_inline_image_loader
    from toolkits.lerobot.gr00t_n16_wm4vla_images import (
        get_wm4vla_image_manifest_from_env,
    )

    manifest = get_wm4vla_image_manifest_from_env()
    if manifest is not None:
        print(
            "Enabled GR00T WM4VLA image replacement: "
            f"records={len(manifest.records)}, "
            f"manifests={[str(path) for path in manifest.manifest_paths]}, "
            f"fallback_to_real={manifest.fallback_to_real}, "
            "policy_state=a[t-D], state_statistics=action"
        )
    install_inline_image_loader()
    runpy.run_module("gr00t.experiment.launch_finetune", run_name="__main__")


if __name__ == "__main__":
    main()
