"""K6 shared-source Tree ablation using Cosmos main conditioning.

This module deliberately reuses the main action-token encoder and delay-AdaLN
parameters.  The learned PAD parameter stays checkpoint-compatible but has zero
numerical and gradient contribution when all six Tree actions are valid.  The
only new modules are parameter-free attention operators.  Six ordinary K1
tokenizer clips are encoded in one VAE batch and packed as ``[O, F1, ..., F6]``
for the joint denoiser forward.
"""

from __future__ import annotations

from typing import Any

import attrs
import torch
from einops import rearrange

from cosmos_predict2._src.predict2.action.models.action_conditioned_video2world_rectified_flow_model import (
    ActionVideo2WorldModelRectifiedFlow,
    Video2WorldModelRectifiedFlowConfig,
)
from cosmos_predict2._src.predict2.action.networks.action_conditioned_minimal_v1_lvg_dit import (
    ActionConditionedMinimalV1LVGDiT,
)
from cosmos_predict2._src.predict2.action.networks.wm4vla_tree_attention import (
    install_wm4vla_k6_tree_attention,
)
from cosmos_predict2._src.predict2.conditioner import DataType
from cosmos_predict2._src.predict2.models.text2world_model_rectified_flow import (
    IS_PREPROCESSED_KEY,
)

K6_TREE_BRANCHES = 6


class K6TreeMainConditionedDiT(ActionConditionedMinimalV1LVGDiT):
    """Main action/delay conditioner with parameter-free K6 Tree attention."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        branches = int(kwargs.pop("k6_tree_branches", K6_TREE_BRANCHES))
        if branches != K6_TREE_BRANCHES:
            raise ValueError(
                f"K6 Tree requires exactly {K6_TREE_BRANCHES} branches, got {branches}"
            )
        super().__init__(*args, **kwargs)
        if self._num_action_slots != branches:
            raise ValueError(
                "K6 Tree must reuse the main six-slot action encoder; "
                f"got {self._num_action_slots} slots"
            )
        if self.patch_temporal != 1:
            raise ValueError("K6 Tree requires patch_temporal=1")
        if self.extra_per_block_abs_pos_emb:
            raise ValueError(
                "K6 Tree requires extra_per_block_abs_pos_emb=False so future "
                "branches do not receive delay-specific temporal positions"
            )
        self._wm4vla_k6_tree_main_conditioning = True
        self._wm4vla_k6_tree_branches = branches
        install_wm4vla_k6_tree_attention(
            self,
            action_context_tokens=branches,
        )

    def _encode_action_prefix(self, action: torch.Tensor) -> torch.Tensor:
        if action.ndim != 3 or action.shape[1] != self._wm4vla_k6_tree_branches:
            raise ValueError(
                "K6 Tree action must contain six ordered real slots [A1,...,A6], "
                f"got {tuple(action.shape)}"
            )
        if not torch.all(action[..., -1] == 1):
            raise ValueError("K6 Tree requires all six action slots to be real")
        # Exactly six tokens [A1,...,A6].  The joint cross mask exposes A1..Ad
        # to Fd; it never materializes or attends to main's learned PAD token.
        return super()._encode_action_prefix(action)


@attrs.define(slots=False)
class K6TreeMainConditioningConfig(Video2WorldModelRectifiedFlowConfig):
    """Rectified-flow contract for one shared source and six delay futures."""

    k6_tree_branches: int = K6_TREE_BRANCHES
    independent_future_time: bool = True

    def __attrs_post_init__(self) -> None:
        super().__attrs_post_init__()
        if self.k6_tree_branches != K6_TREE_BRANCHES:
            raise ValueError(
                f"K6 Tree requires exactly {K6_TREE_BRANCHES} branches"
            )
        if self.state_t != self.k6_tree_branches + 1:
            raise ValueError(
                "K6 Tree requires state_t=7 for [O,F1,...,F6], "
                f"got {self.state_t}"
            )
        if self.min_num_conditional_frames != 1 or self.max_num_conditional_frames != 1:
            raise ValueError("K6 Tree requires exactly one shared conditional source frame")
        if not self.independent_future_time:
            raise ValueError("K6 Tree production mode requires independent future time/noise")


class K6TreeMainConditioningRectifiedFlow(ActionVideo2WorldModelRectifiedFlow):
    """Cosmos rectified flow over the packed ``[O,F1,...,F6]`` latent."""

    config: K6TreeMainConditioningConfig

    def get_data_and_condition(self, data_batch):
        if self.input_image_key in data_batch or self.input_data_key not in data_batch:
            raise ValueError("K6 Tree accepts video batches only")
        video = data_batch[self.input_data_key]
        if video.ndim != 6:
            raise ValueError(
                "K6 Tree video must have shape [B,6,C,pixel_T,H,W], "
                f"got {tuple(video.shape)}"
            )
        branches = self.config.k6_tree_branches
        if video.shape[1] != branches:
            raise ValueError(f"K6 Tree requires {branches} clips, got {video.shape[1]}")
        expected_pixel_frames = self.tokenizer.get_pixel_num_frames(2)
        if video.shape[3] != expected_pixel_frames:
            raise ValueError(
                "Each K6 branch must use the main exact K1 tokenizer input with "
                f"{expected_pixel_frames} pixel frames, got {video.shape[3]}"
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

        batch = int(normalized_video.shape[0])
        flat_video = rearrange(
            normalized_video,
            "b k c t h w -> (b k) c t h w",
        )
        # One batched encode, while each element remains an ordinary K1 clip.
        flat_latent = self.encode(flat_video).contiguous().float()
        if flat_latent.shape[2] != 2:
            raise ValueError(
                f"K6 Tree tokenizer must produce T=2 per K1 clip, got {flat_latent.shape[2]}"
            )
        latent = rearrange(
            flat_latent,
            "(b k) c t h w -> b k c t h w",
            b=batch,
            k=branches,
        )
        sources = latent[:, :, :, 0]
        # A shared latent is valid only when the tokenizer's first latent is
        # causal with respect to the future frames.  Pay for one synchronization
        # per model process to fail closed if a different tokenizer violates
        # that contract; avoid repeating it on every training step.
        if not getattr(self, "_k6_source_latent_contract_validated", False):
            canonical_sources = sources[:, :1].expand_as(sources)
            if not torch.allclose(
                sources,
                canonical_sources,
                rtol=1e-5,
                atol=1e-6,
            ):
                max_difference = (sources - canonical_sources).abs().max().item()
                raise RuntimeError(
                    "K6 Tree requires identical source latents across all delay "
                    f"clips; tokenizer max difference is {max_difference:.6g}"
                )
            self._k6_source_latent_contract_validated = True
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
        # Generic Cosmos callbacks require a five-dimensional raw video.  Keep
        # all six exact K1 clips, but concatenate them only for visualization;
        # the actual conditioner and denoiser continue to use ``packed_latent``.
        visual_video = rearrange(
            normalized_video,
            "b k c t h w -> b c (k t) h w",
        ).contiguous()
        return visual_video, packed_latent, condition

    @staticmethod
    def unpack_tree_latents(
        latent: torch.Tensor,
        *,
        branches: int = K6_TREE_BRANCHES,
    ) -> torch.Tensor:
        """Convert ``[O,F1,...,F6]`` into six independent ``[O,Fd]`` clips."""

        if latent.ndim != 5 or latent.shape[2] != branches + 1:
            raise ValueError(
                f"K6 Tree latent requires T={branches + 1}, got {tuple(latent.shape)}"
            )
        source = latent[:, :, :1].expand(-1, -1, branches, -1, -1)
        clips = torch.stack((source, latent[:, :, 1:]), dim=3)
        return rearrange(
            clips,
            "b c k t h w -> (b k) c t h w",
        ).contiguous()

    @torch.no_grad()
    def decode_tree_branches(self, latent: torch.Tensor) -> torch.Tensor:
        """Decode each K6 branch as the same T=2 LiteVAE input used by main."""

        branches = self.config.k6_tree_branches
        batch = int(latent.shape[0])
        clips = self.unpack_tree_latents(latent, branches=branches)
        decoded = self.tokenizer.decode(clips)
        return rearrange(
            decoded,
            "(b k) c t h w -> b k c t h w",
            b=batch,
            k=branches,
        ).contiguous()

    @torch.no_grad()
    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """Return a 5D callback view without decoding branches as one timeline."""

        branches = self.decode_tree_branches(latent)
        return rearrange(
            branches,
            "b k c t h w -> b c (k t) h w",
        ).contiguous()

    @staticmethod
    def pack_independent_future_draws(
        x0: torch.Tensor,
        future_noise: torch.Tensor,
        future_xt: torch.Tensor,
        future_velocity: torch.Tensor,
        future_timesteps: torch.Tensor,
        future_sigmas: torch.Tensor,
        *,
        branches: int = K6_TREE_BRANCHES,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pack six independent RF draws behind one clean source frame."""

        if x0.ndim != 5 or x0.shape[2] != branches + 1:
            raise ValueError(
                f"K6 Tree x0 requires T={branches + 1}, got {tuple(x0.shape)}"
            )
        expected_future_shape = (
            x0.shape[0] * branches,
            x0.shape[1],
            1,
            x0.shape[3],
            x0.shape[4],
        )
        for label, value in (
            ("noise", future_noise),
            ("xt", future_xt),
            ("velocity", future_velocity),
        ):
            if tuple(value.shape) != expected_future_shape:
                raise ValueError(
                    f"K6 future {label} requires {expected_future_shape}, got {tuple(value.shape)}"
                )
        expected_scalar_shape = (x0.shape[0] * branches,)
        if tuple(future_timesteps.shape) != expected_scalar_shape:
            raise ValueError("K6 future timestep count does not match B*6")
        if tuple(future_sigmas.shape) != expected_scalar_shape:
            raise ValueError("K6 future sigma count does not match B*6")

        batch = int(x0.shape[0])

        def pack_future(value: torch.Tensor) -> torch.Tensor:
            return rearrange(
                value,
                "(b k) c 1 h w -> b c k h w",
                b=batch,
                k=branches,
            ).contiguous()

        source_x0 = x0[:, :, :1]
        source_noise = torch.zeros_like(source_x0)
        packed_noise = torch.cat((source_noise, pack_future(future_noise)), dim=2)
        packed_xt = torch.cat((source_x0, pack_future(future_xt)), dim=2)
        packed_velocity = torch.cat(
            (source_noise - source_x0, pack_future(future_velocity)), dim=2
        )
        timesteps = rearrange(
            future_timesteps, "(b k) -> b k", b=batch, k=branches
        )
        sigmas = rearrange(
            future_sigmas, "(b k) -> b k", b=batch, k=branches
        )
        packed_timesteps = torch.cat(
            (torch.zeros_like(timesteps[:, :1]), timesteps), dim=1
        ).contiguous()
        packed_sigmas = torch.cat(
            (torch.zeros_like(sigmas[:, :1]), sigmas), dim=1
        ).contiguous()
        return (
            packed_noise,
            packed_xt,
            packed_velocity,
            packed_timesteps,
            packed_sigmas,
        )

    @staticmethod
    def independent_future_loss(
        prediction: torch.Tensor,
        target: torch.Tensor,
        time_weights: torch.Tensor,
        *,
        branches: int = K6_TREE_BRANCHES,
    ) -> torch.Tensor:
        """Mean of six ordinary T2 objectives (zero source residual included)."""

        if prediction.shape != target.shape:
            raise ValueError("K6 Tree prediction/target shapes differ")
        if prediction.ndim != 5 or prediction.shape[2] != branches + 1:
            raise ValueError(f"K6 Tree loss requires T={branches + 1}")
        residual = rearrange(
            prediction[:, :, 1:] - target[:, :, 1:],
            "b c k h w -> (b k) c h w",
        )
        branch_loss = residual.square().mean(dim=(1, 2, 3))
        weights = time_weights.reshape(-1).type_as(branch_loss)
        if weights.numel() != branch_loss.numel():
            raise ValueError("K6 Tree time-weight count does not match B*6")
        return 0.5 * torch.mean(weights * branch_loss)

    def training_step(self, data_batch, iteration):
        del iteration
        self._update_train_stats(data_batch)
        if (
            self.config.text_encoder_config is not None
            and self.config.text_encoder_config.compute_online
        ):
            text_embeddings = self.text_encoder.compute_text_embeddings_online(
                data_batch, self.input_caption_key
            )
            data_batch["t5_text_embeddings"] = text_embeddings
            data_batch["t5_text_mask"] = torch.ones(
                text_embeddings.shape[0],
                text_embeddings.shape[1],
                device="cuda",
            )

        _, x0, condition = self.get_data_and_condition(data_batch)
        cp_group = self.get_context_parallel_group()
        cp_size = 1 if cp_group is None else cp_group.size()
        if cp_size != 1:
            raise RuntimeError(f"K6 Tree requires context parallel size 1, got {cp_size}")

        branches = self.config.k6_tree_branches
        batch = int(x0.shape[0])
        future_x0 = rearrange(
            x0[:, :, 1:], "b c k h w -> (b k) c 1 h w"
        ).contiguous()
        future_noise = torch.randn(future_x0.size(), **self.tensor_kwargs_fp32)
        train_time = self.rectified_flow.sample_train_time(batch * branches).to(
            **self.tensor_kwargs_fp32
        )
        timesteps = self.rectified_flow.get_discrete_timestamp(
            train_time, self.tensor_kwargs_fp32
        )

        if self.config.use_high_sigma_strategy:
            high_sigma_mask = (
                torch.rand(timesteps.shape, device=timesteps.device)
                < self.config.high_sigma_ratio
            )
            candidates = self.rectified_flow.noise_scheduler.timesteps.to(
                device=timesteps.device
            )
            candidates = candidates[
                (candidates >= self.config.high_sigma_timesteps_min)
                & (candidates <= self.config.high_sigma_timesteps_max)
            ]
            if len(candidates) == 0:
                raise ValueError("No candidate timesteps found for high sigma strategy")
            sampled = candidates[
                torch.randint(0, len(candidates), timesteps.shape)
            ]
            timesteps = torch.where(high_sigma_mask, sampled, timesteps)

        sigmas = self.rectified_flow.get_sigmas(
            timesteps, self.tensor_kwargs_fp32
        )
        future_xt, future_velocity = self.rectified_flow.get_interpolation(
            future_noise,
            future_x0,
            sigmas.reshape(-1, 1),
        )
        (
            packed_noise,
            packed_xt,
            packed_velocity,
            packed_timesteps,
            packed_sigmas,
        ) = self.pack_independent_future_draws(
            x0,
            future_noise,
            future_xt,
            future_velocity,
            timesteps,
            sigmas,
            branches=branches,
        )

        x0, condition, packed_noise, packed_timesteps = (
            self.broadcast_split_for_model_parallelsim(
                x0, condition, packed_noise, packed_timesteps
            )
        )
        prediction = self.denoise(
            noise=packed_noise,
            xt_B_C_T_H_W=packed_xt.to(**self.tensor_kwargs),
            timesteps_B_T=packed_timesteps,
            condition=condition,
        )
        time_weights = self.rectified_flow.train_time_weight(
            timesteps.reshape(-1, 1), self.tensor_kwargs_fp32
        )
        loss = self.independent_future_loss(
            prediction,
            packed_velocity,
            time_weights,
            branches=branches,
        )
        return {
            "x0": x0,
            "xt": packed_xt,
            "sigma": packed_sigmas,
            "condition": condition,
            "model_pred": prediction,
            "edm_loss": loss,
            "k6_tree_ordinary_t2_mean_loss": loss.detach(),
            "k6_tree_future_mean_loss": (2 * loss).detach(),
            "k6_tree_future_timesteps": rearrange(
                timesteps, "(b k) -> b k", b=batch, k=branches
            ).detach(),
        }, loss

    @torch.no_grad()
    def generate_samples_from_batch(
        self,
        data_batch,
        *args,
        state_shape=None,
        **kwargs,
    ):
        if state_shape is None:
            video = data_batch[self.input_data_key]
            height, width = video.shape[-2:]
            state_shape = [
                self.config.state_ch,
                self.config.state_t,
                height // self.tokenizer.spatial_compression_factor,
                width // self.tokenizer.spatial_compression_factor,
            ]
        return super().generate_samples_from_batch(
            data_batch,
            *args,
            state_shape=state_shape,
            **kwargs,
        )
