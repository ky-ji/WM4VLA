"""Hydra registrations for the Cosmos-main K6 Tree ablation."""

import copy

from hydra.core.config_store import ConfigStore

from cosmos_predict2._src.imaginaire.lazy_config import LazyCall as L
from cosmos_predict2._src.predict2.action.configs.action_conditioned.net import (
    COSMOS_V1_2B_NET_MININET,
)
from wm4vla.models.k6_tree_main_conditioning import (
    K6TreeMainConditionedDiT,
    K6TreeMainConditioningConfig,
    K6TreeMainConditioningRectifiedFlow,
)

COSMOS_V1_2B_K6_TREE_MAIN_CONDITIONING = copy.deepcopy(COSMOS_V1_2B_NET_MININET)
COSMOS_V1_2B_K6_TREE_MAIN_CONDITIONING["_target_"] = K6TreeMainConditionedDiT
COSMOS_V1_2B_K6_TREE_MAIN_CONDITIONING.k6_tree_branches = 6

K6_TREE_MAIN_CONDITIONING_FSDP_RECTIFIED_FLOW = dict(
    trainer=dict(distributed_parallelism="fsdp"),
    model=L(K6TreeMainConditioningRectifiedFlow)(
        config=K6TreeMainConditioningConfig(
            fsdp_shard_size=8,
            state_t=7,
            min_num_conditional_frames=1,
            max_num_conditional_frames=1,
            conditional_frames_probs=None,
        ),
        _recursive_=False,
    ),
)


def register_k6_tree_main_conditioning() -> None:
    """Register opt-in net/model groups without changing Cosmos defaults."""

    cs = ConfigStore.instance()
    cs.store(
        group="net",
        package="model.config.net",
        name="cosmos_v1_2B_k6_tree_main_conditioning",
        node=COSMOS_V1_2B_K6_TREE_MAIN_CONDITIONING,
    )
    cs.store(
        group="model",
        package="_global_",
        name="k6_tree_main_conditioned_video2world_fsdp_rectified_flow",
        node=K6_TREE_MAIN_CONDITIONING_FSDP_RECTIFIED_FLOW,
    )
