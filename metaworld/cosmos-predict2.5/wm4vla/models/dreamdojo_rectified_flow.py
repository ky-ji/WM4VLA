"""DreamDojo rectified-flow model with exact uneven-batch loss weighting."""

from __future__ import annotations

import attrs
import torch
from einops import rearrange
from megatron.core import parallel_state

from cosmos_predict2._src.predict2.action.models.action_conditioned_video2world_rectified_flow_model import (
    ActionVideo2WorldModelRectifiedFlow,
    Video2WorldModelRectifiedFlowConfig,
)
from cosmos_predict2._src.predict2.conditioner import DataType
from cosmos_predict2._src.predict2.models.text2world_model_rectified_flow import (
    IS_PREPROCESSED_KEY,
)
from cosmos_predict2._src.predict2.networks.model_weights_stats import WeightTrainingStat
from wm4vla.distributed.exact_global_batch import global_mean_loss_scale, rank_batch_size


@attrs.define(slots=False)
class DreamDojoMetaWorldRectifiedFlowConfig(Video2WorldModelRectifiedFlowConfig):
    """Training contract for an exact-global-batch DreamDojo run."""

    exact_global_batch_size: int = 128
    expected_data_parallel_world_size: int = 21
    reset_foundation_training_stats: bool = True
    shared_delay_k6_exact: bool = False
    shared_delay_k6_branches: int = 6

    def __attrs_post_init__(self) -> None:
        super().__attrs_post_init__()
        if self.exact_global_batch_size <= 0:
            raise ValueError("exact_global_batch_size must be positive")
        if self.expected_data_parallel_world_size <= 0:
            raise ValueError("expected_data_parallel_world_size must be positive")
        if self.shared_delay_k6_branches != 6:
            raise ValueError("DreamDojo K6 exact mode requires exactly six branches")
        if self.shared_delay_k6_exact and self.state_t != 7:
            raise ValueError("DreamDojo K6 exact mode requires state_t=7 for [O,F1..F6]")


class DreamDojoMetaWorldActionVideo2WorldModelRectifiedFlow(ActionVideo2WorldModelRectifiedFlow):
    """Preserve a true 128-example mean across unequal rank-local batches."""

    config: DreamDojoMetaWorldRectifiedFlowConfig

    _TRAINING_STAT_BUFFER_NAMES = (
        "accum_video_sample_counter",
        "accum_image_sample_counter",
        "accum_iteration",
        "accum_train_in_hours",
    )

    def get_data_and_condition(self, data_batch):
        if not self.config.shared_delay_k6_exact:
            return super().get_data_and_condition(data_batch)

        if self.input_image_key in data_batch or self.input_data_key not in data_batch:
            raise ValueError("K6 exact mode accepts video batches only")
        video = data_batch[self.input_data_key]
        expected_pixel_frames = self.tokenizer.get_pixel_num_frames(2)
        expected_shape_rank = 6
        if video.ndim != expected_shape_rank:
            raise ValueError(
                "K6 exact video must have shape [B,6,C,5,H,W], "
                f"got {tuple(video.shape)}"
            )
        if video.shape[1] != self.config.shared_delay_k6_branches:
            raise ValueError(
                f"K6 exact video requires six branches, got {video.shape[1]}"
            )
        if video.shape[3] != expected_pixel_frames:
            raise ValueError(
                f"Each K6 branch must be an exact K1 pixel clip of {expected_pixel_frames} "
                f"frames, got {video.shape[3]}"
            )
        if data_batch.get(IS_PREPROCESSED_KEY, False) is True:
            if not torch.is_floating_point(video):
                raise TypeError("Preprocessed K6 video must be floating point")
            normalized_video = video
        else:
            if video.dtype != torch.uint8:
                raise TypeError(f"Raw K6 video must be uint8, got {video.dtype}")
            normalized_video = video.to(**self.tensor_kwargs) / 127.5 - 1.0
            data_batch[self.input_data_key] = normalized_video
            data_batch[IS_PREPROCESSED_KEY] = True

        batch, branches, channels, pixel_time, height, width = normalized_video.shape
        flat_video = rearrange(
            normalized_video,
            "b k c t h w -> (b k) c t h w",
        )
        flat_latent = self.encode(flat_video).contiguous().float()
        if flat_latent.shape[2] != 2:
            raise ValueError(
                f"K6 exact LightVAE path requires T=2 per branch, got {flat_latent.shape[2]}"
            )
        latent = rearrange(
            flat_latent,
            "(b k) c t h w -> b k c t h w",
            b=batch,
            k=branches,
        )
        sources = latent[:, :, :, 0]
        if not torch.equal(sources, sources[:, :1].expand_as(sources)):
            raise RuntimeError("K6 source LightVAE latent is not bitwise shared across delays")
        source = sources[:, 0].unsqueeze(2)
        futures = rearrange(latent[:, :, :, 1], "b k c h w -> b c k h w")
        packed_latent = torch.cat((source, futures), dim=2).contiguous()

        condition = self.conditioner(data_batch).edit_data_type(DataType.VIDEO)
        condition = condition.set_video_condition(
            gt_frames=packed_latent.to(**self.tensor_kwargs),
            random_min_num_conditional_frames=1,
            random_max_num_conditional_frames=1,
            num_conditional_frames=1,
            conditional_frames_probs=None,
        )
        return normalized_video, packed_latent, condition

    def _compute_loss_step(self, data_batch, iteration):
        output_batch, loss = super()._compute_loss_step(data_batch, iteration)
        if not self.config.shared_delay_k6_exact:
            return output_batch, loss

        packed_time = int(output_batch["model_pred"].shape[2])
        expected_time = self.config.shared_delay_k6_branches + 1
        if packed_time != expected_time:
            raise RuntimeError(
                f"K6 loss requires packed latent T={expected_time}, got {packed_time}"
            )
        # ``denoise_replace_gt_frames`` makes the source-frame residual exactly
        # zero.  The base objective averages over seven frames, so 7/6 converts
        # it to the requested mean over the six futures with no source loss.
        loss = loss * (expected_time / self.config.shared_delay_k6_branches)
        output_batch["edm_loss"] = loss
        output_batch["k6_future_branch_mean_loss"] = loss.detach()
        return output_batch, loss

    def _reset_foundation_training_stats_if_fresh(self, iteration: int) -> None:
        """Start WM4VLA counters at zero without damaging exact resumes.

        The released DreamDojo DCP carries non-zero (and, for the integer
        fields, nonsensical) training-stat buffers.  They describe neither
        this MetaWorld run nor its sample budget.  A foundation-only load
        returns trainer iteration zero, whereas a full WM4VLA resume restores
        a positive trainer iteration.  Reset exactly once on the former path
        so saved counters equal this run's sample presentations; never reset
        them on a same-phase resume.
        """

        if (
            iteration != 0
            or not self.config.reset_foundation_training_stats
            or getattr(self, "_wm4vla_foundation_stats_reset", False)
        ):
            return

        with torch.no_grad():
            for network_name in ("net", "net_ema"):
                network = getattr(self, network_name, None)
                if network is None:
                    continue
                for buffer_name in self._TRAINING_STAT_BUFFER_NAMES:
                    buffer = getattr(network, buffer_name, None)
                    if isinstance(buffer, torch.Tensor):
                        buffer.zero_()
        self._wm4vla_foundation_stats_reset = True

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """Keep compatibility with consolidated, optimizer-free DreamDojo files.

        The pinned official DCP contains both ``net.*`` and ``net_ema.*``.  The
        mirroring fallback only applies if a future consolidated checkpoint
        contains a regular net but no EMA net.  The released DreamDojo source
        checkpoint predates WM4VLA's explicit delay embedder; if those weights
        are absent, its output heads remain zero-initialized so delay starts as
        an exact no-op and learns during MetaWorld tuning.
        """

        has_regular_net = any(key.startswith("net.") for key in state_dict)
        has_ema_net = any(key.startswith("net_ema.") for key in state_dict)
        has_delay_weights = any("delay_embedder_" in key for key in state_dict)
        if has_regular_net and hasattr(self, "net_ema") and not has_ema_net:
            state_dict = state_dict.copy()
            for key, value in tuple(state_dict.items()):
                if key.startswith("net."):
                    state_dict[f"net_ema.{key.removeprefix('net.')}"] = value

        result = super().load_state_dict(state_dict, strict=strict, assign=assign)
        if not has_delay_weights:
            for network_name in ("net", "net_ema"):
                network = getattr(self, network_name, None)
                if network is None:
                    continue
                for embedder_name in ("delay_embedder_B_D", "delay_embedder_B_3D"):
                    embedder = getattr(network, embedder_name, None)
                    if embedder is not None:
                        torch.nn.init.zeros_(embedder.fc2.weight)
                        torch.nn.init.zeros_(embedder.fc2.bias)
        return result

    def _update_train_stats(self, data_batch: dict[str, torch.Tensor]) -> None:
        """Record the exact global presentation count on every rank.

        The base implementation estimates the global count as
        ``local_batch * data_parallel_size``.  That is incorrect for the
        deterministic 7/7/6x19 partition and would make the registered
        counters diverge between ranks.  Every optimizer step presents exactly
        128 examples globally, irrespective of whether this rank sees six or
        seven of them.
        """

        if not isinstance(self.net, WeightTrainingStat):
            return
        increment = self.config.exact_global_batch_size
        if self.config.shared_delay_k6_exact:
            increment *= self.config.shared_delay_k6_branches
        if self.is_image_batch(data_batch):
            self.net.accum_image_sample_counter += increment
        else:
            self.net.accum_video_sample_counter += increment

    def training_step(
        self, data_batch: dict[str, torch.Tensor], iteration: int
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        if not parallel_state.is_initialized():
            raise RuntimeError("DreamDojo exact-batch training requires initialized Megatron parallel state")
        world_size = int(parallel_state.get_data_parallel_world_size())
        rank = int(parallel_state.get_data_parallel_rank())
        if world_size != self.config.expected_data_parallel_world_size:
            raise RuntimeError(
                "DreamDojo training expected data-parallel world size "
                f"{self.config.expected_data_parallel_world_size}, got {world_size}"
            )

        local_batch_size = int(data_batch[self.input_data_key].shape[0])
        expected_local_batch_size = rank_batch_size(
            self.config.exact_global_batch_size,
            world_size,
            rank,
        )
        if local_batch_size != expected_local_batch_size:
            raise RuntimeError(
                f"data-parallel rank {rank} expected local batch {expected_local_batch_size}, "
                f"got {local_batch_size}"
            )

        self._reset_foundation_training_stats_if_fresh(iteration)
        output_batch, local_mean_loss = super().training_step(data_batch, iteration)
        scale = global_mean_loss_scale(
            local_batch_size,
            self.config.exact_global_batch_size,
            world_size,
        )
        global_mean_contribution = local_mean_loss * scale
        output_batch["edm_loss_local_mean"] = local_mean_loss.detach()
        output_batch["edm_loss"] = global_mean_contribution
        output_batch["exact_global_batch_loss_scale"] = torch.as_tensor(
            scale,
            device=global_mean_contribution.device,
            dtype=global_mean_contribution.dtype,
        )
        return output_batch, global_mean_contribution
