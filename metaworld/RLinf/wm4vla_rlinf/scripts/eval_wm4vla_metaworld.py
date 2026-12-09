# Copyright 2025 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Hydra entrypoint for standalone WM4VLA MetaWorld evaluation."""

from __future__ import annotations

import json
import pathlib
import sys

import hydra
import torch.multiprocessing as mp
from omegaconf import OmegaConf


_THIS_FILE = pathlib.Path(__file__).resolve()
_WM4VLA_ROOT = _THIS_FILE.parents[1]
_SRC_ROOT = _WM4VLA_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from rlinf.config import validate_cfg  # noqa: E402
from rlinf.scheduler import Cluster  # noqa: E402
from rlinf.utils.placement import HybridComponentPlacement  # noqa: E402
from rlinf.workers.rollout.hf.huggingface_worker import (  # noqa: E402
    MultiStepRolloutWorker,
)
from wm4vla_rlinf.runners import EmbodiedWm4vlaEvalRunner  # noqa: E402
from wm4vla_rlinf.workers import Wm4vlaEvalEnvWorker  # noqa: E402

mp.set_start_method("spawn", force=True)


@hydra.main(
    version_base="1.1",
    config_path="../configs",
    config_name="metaworld_pi05_wm4vla",
)
def main(cfg) -> None:
    cfg.runner.only_eval = True
    cfg = validate_cfg(cfg)
    print(json.dumps(OmegaConf.to_container(cfg, resolve=True), indent=2))

    cluster = Cluster(cluster_cfg=cfg.cluster)
    component_placement = HybridComponentPlacement(cfg, cluster)

    rollout_group = MultiStepRolloutWorker.create_group(cfg).launch(
        cluster,
        name=cfg.rollout.group_name,
        placement_strategy=component_placement.get_strategy("rollout"),
    )
    env_group = Wm4vlaEvalEnvWorker.create_group(cfg).launch(
        cluster,
        name=cfg.env.group_name,
        placement_strategy=component_placement.get_strategy("env"),
    )

    runner = EmbodiedWm4vlaEvalRunner(
        cfg=cfg,
        rollout=rollout_group,
        env=env_group,
    )
    runner.init_workers()
    runner.run()


if __name__ == "__main__":
    main()
