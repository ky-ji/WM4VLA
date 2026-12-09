"""Hydra registrations for DreamDojo-compatible MetaWorld training."""

from hydra.core.config_store import ConfigStore

from cosmos_predict2._src.imaginaire.lazy_config import LazyCall as L
from wm4vla.models.dreamdojo_rectified_flow import (
    DreamDojoMetaWorldActionVideo2WorldModelRectifiedFlow,
    DreamDojoMetaWorldRectifiedFlowConfig,
)


DREAMDOJO_2B_METAWORLD_FSDP_RECTIFIED_FLOW = dict(
    trainer=dict(distributed_parallelism="fsdp"),
    model=L(DreamDojoMetaWorldActionVideo2WorldModelRectifiedFlow)(
        config=DreamDojoMetaWorldRectifiedFlowConfig(
            fsdp_shard_size=7,
            state_t=2,
            exact_global_batch_size=128,
            expected_data_parallel_world_size=21,
        ),
        _recursive_=False,
    ),
)


def register_dreamdojo_models() -> None:
    ConfigStore.instance().store(
        group="model",
        package="_global_",
        name="dreamdojo_metaworld_video2world_fsdp_rectified_flow",
        node=DREAMDOJO_2B_METAWORLD_FSDP_RECTIFIED_FLOW,
    )
