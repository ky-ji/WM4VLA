# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import List, Optional, Tuple

import torch
import torch.amp as amp
import torch.nn as nn
from einops import rearrange

from cosmos_predict2._src.imaginaire.utils import log
from cosmos_predict2._src.predict2.action.networks.dreamdojo_vlash_attention import (
    FULL_SELF_ATTENTION_MODE,
    VLASH_K6_BRANCHES,
    VLASH_K6_SHARED_ACTION_EXACT_V1,
    VLASH_PREFIX_CAUSAL_FLEX_K1_ISO_V1,
    VLASH_PREFIX_CAUSAL_FLEX_V1,
    install_dreamdojo_self_attention_mode,
    validate_dreamdojo_self_attention_mode,
)
from cosmos_predict2._src.predict2.action.networks.structured_action_conditioning import (
    STRUCTURED_CONDITIONING_MODES,
    StructuredActionConditioner,
    add_residual_to_last_context_token,
    add_residual_to_last_latent,
    restore_structured_action_slots,
)
from cosmos_predict2._src.predict2.conditioner import DataType
from cosmos_predict2._src.predict2.networks.minimal_v4_dit import CheckpointMode, MiniTrainDIT
from wm4vla.configs.wm_conditioning import (
    DELAY_SCALAR_DIM,
    DREAMDOJO_METAWORLD_ACTION_CHUNK_LEN,
    METAWORLD_ACTION_SLOT_DIM,
)


def _pack_k6_tree_timesteps(
    timesteps_B_T: torch.Tensor,
    *,
    branches: int,
) -> torch.Tensor:
    """Keep shared O at t=0 and give every future its diffusion timestep."""

    if timesteps_B_T.ndim == 1:
        timesteps_B_T = timesteps_B_T.unsqueeze(1)
    if timesteps_B_T.ndim != 2:
        raise ValueError(
            "K6 Tree timesteps must have shape [B], [B,1], or [B,7], "
            f"got {tuple(timesteps_B_T.shape)}"
        )
    expected_time = branches + 1
    if timesteps_B_T.shape[1] == 1:
        future_timesteps = timesteps_B_T.expand(-1, branches)
    elif timesteps_B_T.shape[1] == expected_time:
        future_timesteps = timesteps_B_T[:, 1:]
    else:
        raise ValueError(
            "K6 Tree diffusion timestep must be global or per packed frame; "
            f"got {timesteps_B_T.shape[1]} values"
        )
    return torch.cat(
        (torch.zeros_like(future_timesteps[:, :1]), future_timesteps),
        dim=1,
    ).contiguous()


def _pack_k6_tree_delay_embedding(
    delay_embedding: torch.Tensor,
    *,
    branches: int,
) -> torch.Tensor:
    """Prepend a true zero for shared O and preserve F1..F6 delay embeddings."""

    if delay_embedding.ndim != 3 or delay_embedding.shape[1] != branches:
        raise ValueError(
            f"K6 Tree delay conditioning requires [B,{branches},D], "
            f"got {tuple(delay_embedding.shape)}"
        )
    return torch.cat(
        (torch.zeros_like(delay_embedding[:, :1]), delay_embedding),
        dim=1,
    ).contiguous()


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.activation = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def reset_parameters(self) -> None:
        self.fc1.reset_parameters()
        self.fc2.reset_parameters()

    def forward(self, x):
        x = self.fc1(x)
        x = self.activation(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class ActionConditionedMinimalV1LVGDiT(MiniTrainDIT):
    def __init__(
        self,
        *args,
        timestep_scale: float = 1.0,
        use_action_condition: bool = True,
        use_horizon_condition: bool = True,
        **kwargs,
    ):
        assert "in_channels" in kwargs, "in_channels must be provided"
        kwargs["in_channels"] += 1  # Add 1 for the condition mask

        action_dim = kwargs.get("action_dim", 10 * 8)
        if "action_dim" in kwargs:
            del kwargs["action_dim"]

        num_action_per_chunk = kwargs.get("num_action_per_chunk", 12)
        if "num_action_per_chunk" in kwargs:
            del kwargs["num_action_per_chunk"]

        crossattn_emb_channels = kwargs.get("crossattn_emb_channels", 1024)

        # NOTE: this is not used in the original code, but we need it for the rectified flow model

        self.timestep_scale = timestep_scale
        self.use_action_condition = use_action_condition
        self.use_horizon_condition = use_horizon_condition
        log.info(f"timestep_scale: {timestep_scale}")
        log.info(
            "conditioning: "
            f"action={use_action_condition}, horizon={use_horizon_condition}"
        )

        super().__init__(*args, **kwargs)

        self._action_slot_dim = action_dim
        self._num_action_slots = num_action_per_chunk
        # Keep the whole action prefix while avoiding a very large projection head.
        self._action_slot_hidden_dim = max(self.model_channels // 4, 128)

        self.action_slot_embedder = Mlp(
            in_features=self._action_slot_dim,
            hidden_features=self.model_channels * 2,
            out_features=self._action_slot_hidden_dim,
            act_layer=lambda: nn.GELU(approximate="tanh"),
            drop=0,
        )
        self.action_position_embedding = nn.Parameter(
            torch.zeros(1, self._num_action_slots, self._action_slot_hidden_dim)
        )
        nn.init.normal_(self.action_position_embedding, std=0.02)

        self.action_context_proj = Mlp(
            in_features=self._action_slot_hidden_dim,
            hidden_features=self.model_channels * 2,
            out_features=crossattn_emb_channels,
            act_layer=lambda: nn.GELU(approximate="tanh"),
            drop=0,
        )
        self.action_context_norm = nn.LayerNorm(crossattn_emb_channels)
        self.action_context_type_embedding = nn.Parameter(torch.zeros(1, 1, crossattn_emb_channels))
        self.action_context_pad_token = nn.Parameter(torch.zeros(1, 1, crossattn_emb_channels))
        nn.init.normal_(self.action_context_type_embedding, std=0.02)
        nn.init.normal_(self.action_context_pad_token, std=0.02)
        self.delay_embedder_B_D = Mlp(
            in_features=DELAY_SCALAR_DIM,
            hidden_features=self.model_channels * 4,
            out_features=self.model_channels,
            act_layer=lambda: nn.GELU(approximate="tanh"),
            drop=0,
        )
        self.delay_embedder_B_3D = Mlp(
            in_features=DELAY_SCALAR_DIM,
            hidden_features=self.model_channels * 4,
            out_features=self.model_channels * 3,
            act_layer=lambda: nn.GELU(approximate="tanh"),
            drop=0,
        )
        self._reset_action_conditioning_parameters()

    def _reset_action_conditioning_parameters(self) -> None:
        """Initialize modules created after ``MiniTrainDIT.__init__``.

        DreamDojo constructs the network on ``meta`` and later calls
        ``to_empty`` followed by ``init_weights``.  These action/delay modules
        are created after the base constructor, so the base initializer cannot
        see them without this explicit second-stage reset.
        """

        module_names = (
            "action_slot_embedder",
            "action_context_proj",
            "delay_embedder_B_D",
            "delay_embedder_B_3D",
        )
        if not all(hasattr(self, name) for name in module_names):
            return
        for name in module_names:
            getattr(self, name).reset_parameters()
        nn.init.normal_(self.action_position_embedding, std=0.02)
        self.action_context_norm.reset_parameters()
        nn.init.normal_(self.action_context_type_embedding, std=0.02)
        nn.init.normal_(self.action_context_pad_token, std=0.02)

    def init_weights(self) -> None:
        super().init_weights()
        self._reset_action_conditioning_parameters()

    def _encode_action_prefix(self, action: torch.Tensor) -> torch.Tensor:
        if action.ndim != 3:
            raise ValueError(f"Expected action with shape [B, T, D], got {tuple(action.shape)}")
        if action.shape[2] != self._action_slot_dim:
            raise ValueError(
                f"Expected action slot dim {self._action_slot_dim}, got {action.shape[2]}"
            )
        if action.shape[1] > self._num_action_slots:
            raise ValueError(
                f"Expected at most {self._num_action_slots} action slots, got {action.shape[1]}"
            )

        valid_mask = action[..., -1:].type_as(action)
        slot_features = self.action_slot_embedder(action)
        slot_features = slot_features + self.action_position_embedding[:, : action.shape[1], :].type_as(slot_features)

        if action.shape[1] < self._num_action_slots:
            pad_slots = self._num_action_slots - action.shape[1]
            pad = torch.zeros(
                action.shape[0],
                pad_slots,
                self._action_slot_hidden_dim,
                dtype=slot_features.dtype,
                device=slot_features.device,
            )
            slot_features = torch.cat([slot_features, pad], dim=1)
            valid_mask = torch.cat(
                [
                    valid_mask,
                    torch.zeros(action.shape[0], pad_slots, 1, dtype=valid_mask.dtype, device=valid_mask.device),
                ],
                dim=1,
            )

        action_context = self.action_context_proj(slot_features)
        action_context = self.action_context_norm(action_context)
        action_context = (
            action_context * valid_mask
            + self.action_context_pad_token.type_as(action_context) * (1.0 - valid_mask)
            + self.action_context_type_embedding.type_as(action_context)
        )
        return action_context

    def _get_action_context(self, action: torch.Tensor) -> Optional[torch.Tensor]:
        if not self.use_action_condition:
            return None
        return self._encode_action_prefix(action)

    def _get_horizon_embeddings(
        self,
        delay_scalar: torch.Tensor,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if not self.use_horizon_condition:
            return None, None
        if delay_scalar.ndim == 1:
            delay_scalar = delay_scalar.unsqueeze(1)
        if delay_scalar.ndim == 2:
            delay_scalar = delay_scalar.unsqueeze(1)
        return (
            self.delay_embedder_B_D(delay_scalar),
            self.delay_embedder_B_3D(delay_scalar),
        )

    def _project_crossattn_for_batch(
        self, crossattn_emb: torch.Tensor, *, batch_size: int
    ) -> torch.Tensor:
        if crossattn_emb.ndim != 3 or int(crossattn_emb.shape[0]) != batch_size:
            raise ValueError(
                f"cross-attention batch must equal video batch {batch_size}, "
                f"got {tuple(crossattn_emb.shape)}"
            )
        if self.use_crossattn_projection:
            crossattn_emb = self.crossattn_proj(crossattn_emb)
        return crossattn_emb

    def forward(
        self,
        x_B_C_T_H_W: torch.Tensor,
        timesteps_B_T: torch.Tensor,
        crossattn_emb: torch.Tensor,
        condition_video_input_mask_B_C_T_H_W: Optional[torch.Tensor] = None,
        fps: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
        data_type: Optional[DataType] = DataType.VIDEO,
        img_context_emb: Optional[torch.Tensor] = None,
        action: Optional[torch.Tensor] = None,
        delay_scalar: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor | List[torch.Tensor] | Tuple[torch.Tensor, List[torch.Tensor]]:
        del kwargs
        batch_size = int(x_B_C_T_H_W.shape[0])

        if data_type == DataType.VIDEO:
            x_B_C_T_H_W = torch.cat([x_B_C_T_H_W, condition_video_input_mask_B_C_T_H_W.type_as(x_B_C_T_H_W)], dim=1)
        else:
            B, _, T, H, W = x_B_C_T_H_W.shape
            x_B_C_T_H_W = torch.cat(
                [x_B_C_T_H_W, torch.zeros((B, 1, T, H, W), dtype=x_B_C_T_H_W.dtype, device=x_B_C_T_H_W.device)], dim=1
            )

        # NOTE: we need to scale the timesteps, which is added for rectified flow model
        timesteps_B_T = timesteps_B_T * self.timestep_scale

        assert action is not None, "action must be provided"
        assert delay_scalar is not None, "delay_scalar must be provided"
        action_context = self._get_action_context(action)
        if action_context is not None and int(action_context.shape[0]) != batch_size:
            raise ValueError(
                f"action context batch must equal video batch {batch_size}, "
                f"got {int(action_context.shape[0])}"
            )
        delay_emb_B_D, delay_emb_B_3D = self._get_horizon_embeddings(
            delay_scalar
        )

        intermediate_feature_ids = None

        assert isinstance(data_type, DataType), (
            f"Expected DataType, got {type(data_type)}. We need discuss this flag later."
        )
        x_B_T_H_W_D, rope_emb_L_1_1_D, extra_pos_emb_B_T_H_W_D_or_T_H_W_B_D = self.prepare_embedded_sequence(
            x_B_C_T_H_W,
            fps=fps,
            padding_mask=padding_mask,
        )
        latent_time = int(x_B_T_H_W_D.shape[1])
        joint_delay_tree = bool(
            getattr(self, "_wm4vla_k6_tree_main_conditioning", False)
        )
        self_attention_mode = getattr(
            self, "_self_attention_mode", FULL_SELF_ATTENTION_MODE
        )
        if joint_delay_tree:
            branches = int(getattr(self, "_wm4vla_k6_tree_branches", 6))
            expected_time = branches + 1
            if latent_time != expected_time:
                raise ValueError(
                    "K6 Tree main-conditioning mode requires packed latent "
                    f"[O,F1,...,F{branches}] with T={expected_time}, got T={latent_time}"
                )
            if rope_emb_L_1_1_D is None:
                raise ValueError("K6 Tree main-conditioning mode requires 3D RoPE")
            tokens_per_frame = int(x_B_T_H_W_D.shape[2] * x_B_T_H_W_D.shape[3])
            expected_rope_tokens = latent_time * tokens_per_frame
            if rope_emb_L_1_1_D.shape[0] != expected_rope_tokens:
                raise ValueError(
                    "K6 Tree RoPE/video shape mismatch: "
                    f"{rope_emb_L_1_1_D.shape[0]} versus {expected_rope_tokens}"
                )
            source_rope = rope_emb_L_1_1_D[:tokens_per_frame]
            k1_future_rope = rope_emb_L_1_1_D[
                tokens_per_frame : 2 * tokens_per_frame
            ]
            # Delay is already represented by the explicit main delay MLP.
            # Reusing K1's future position prevents temporal RoPE from becoming
            # a second, implicit delay-control channel.
            rope_emb_L_1_1_D = torch.cat(
                (source_rope, *([k1_future_rope] * branches)), dim=0
            )
        elif self_attention_mode == VLASH_K6_SHARED_ACTION_EXACT_V1:
            expected_time = VLASH_K6_BRANCHES + 1
            if latent_time != expected_time:
                raise ValueError(
                    f"{VLASH_K6_SHARED_ACTION_EXACT_V1} requires exactly {expected_time} "
                    f"latent frames [O,F1..F6], got {latent_time}"
                )
            if rope_emb_L_1_1_D is None:
                raise ValueError(f"{VLASH_K6_SHARED_ACTION_EXACT_V1} requires 3D RoPE")
            tokens_per_frame = int(x_B_T_H_W_D.shape[2] * x_B_T_H_W_D.shape[3])
            if rope_emb_L_1_1_D.shape[0] != latent_time * tokens_per_frame:
                raise ValueError(
                    "K6 RoPE/video shape mismatch: "
                    f"{rope_emb_L_1_1_D.shape[0]} versus {latent_time * tokens_per_frame}"
                )
            source_rope = rope_emb_L_1_1_D[:tokens_per_frame]
            k1_future_rope = rope_emb_L_1_1_D[
                tokens_per_frame : 2 * tokens_per_frame
            ]
            rope_emb_L_1_1_D = torch.cat(
                (source_rope, *([k1_future_rope] * VLASH_K6_BRANCHES)), dim=0
            )

        crossattn_emb = self._project_crossattn_for_batch(
            crossattn_emb, batch_size=batch_size
        )

        if action_context is not None:
            crossattn_emb = torch.cat(
                [crossattn_emb, action_context.type_as(crossattn_emb)],
                dim=1,
            )

        if img_context_emb is not None:
            assert self.extra_image_context_dim is not None, (
                "extra_image_context_dim must be set if img_context_emb is provided"
            )
            img_context_emb = self.img_context_proj(img_context_emb)
            context_input = (crossattn_emb, img_context_emb)
        else:
            context_input = crossattn_emb

        with amp.autocast("cuda", enabled=self.use_wan_fp32_strategy, dtype=torch.float32):
            if joint_delay_tree:
                # Training already supplies [0,t1,...,t6], whereas the sampler
                # supplies one global t.  Normalize both paths before t_embedder
                # so shared O is always the clean t=0 source.
                timesteps_B_T = _pack_k6_tree_timesteps(
                    timesteps_B_T,
                    branches=branches,
                )
            elif timesteps_B_T.ndim == 1:
                timesteps_B_T = timesteps_B_T.unsqueeze(1)
            t_embedding_B_T_D, adaln_lora_B_T_3D = self.t_embedder(timesteps_B_T)

            if self.use_horizon_condition:
                assert delay_emb_B_D is not None
                assert delay_emb_B_3D is not None
                if joint_delay_tree:
                    # Zero after the MLP so its learned biases cannot put one of
                    # six incompatible delay values into the shared source O.
                    delay_emb_B_D = _pack_k6_tree_delay_embedding(
                        delay_emb_B_D,
                        branches=branches,
                    )
                    delay_emb_B_3D = _pack_k6_tree_delay_embedding(
                        delay_emb_B_3D,
                        branches=branches,
                    )
                elif self_attention_mode == VLASH_PREFIX_CAUSAL_FLEX_K1_ISO_V1:
                    if latent_time != 2:
                        raise ValueError(
                            f"{VLASH_PREFIX_CAUSAL_FLEX_K1_ISO_V1} requires exactly two latent frames, "
                            f"got {latent_time}"
                        )
                    if t_embedding_B_T_D.shape[1] not in {1, latent_time}:
                        raise ValueError(
                            "K1-ISO diffusion timestep must be global or per latent frame; "
                            f"got {t_embedding_B_T_D.shape[1]} values for {latent_time} frames"
                        )
                    if delay_emb_B_D.shape[1] != 1 or delay_emb_B_3D.shape[1] != 1:
                        raise ValueError(
                            "K1-ISO delay embedding must contain one branch scalar per sample"
                        )
                    delay_emb_B_D = torch.cat(
                        (torch.zeros_like(delay_emb_B_D), delay_emb_B_D), dim=1
                    )
                    delay_emb_B_3D = torch.cat(
                        (torch.zeros_like(delay_emb_B_3D), delay_emb_B_3D), dim=1
                    )
                elif self_attention_mode == VLASH_K6_SHARED_ACTION_EXACT_V1:
                    expected_time = VLASH_K6_BRANCHES + 1
                    if latent_time != expected_time:
                        raise ValueError(
                            f"{VLASH_K6_SHARED_ACTION_EXACT_V1} requires {expected_time} "
                            f"latent frames, got {latent_time}"
                        )
                    if t_embedding_B_T_D.shape[1] not in {1, latent_time}:
                        raise ValueError(
                            "K6 diffusion timestep must be global or per packed frame; "
                            f"got {t_embedding_B_T_D.shape[1]} values"
                        )
                    if (
                        delay_emb_B_D.shape[1] != VLASH_K6_BRANCHES
                        or delay_emb_B_3D.shape[1] != VLASH_K6_BRANCHES
                    ):
                        raise ValueError(
                            f"K6 delay conditioning requires exactly {VLASH_K6_BRANCHES} "
                            "ordered branch scalars"
                        )
                    delay_emb_B_D = torch.cat(
                        (
                            torch.zeros_like(delay_emb_B_D[:, :1]),
                            delay_emb_B_D,
                        ),
                        dim=1,
                    )
                    delay_emb_B_3D = torch.cat(
                        (
                            torch.zeros_like(delay_emb_B_3D[:, :1]),
                            delay_emb_B_3D,
                        ),
                        dim=1,
                    )

                # Keep global delay in the timestep path; action sequence is
                # provided separately as cross-attention context tokens.
                t_embedding_B_T_D = t_embedding_B_T_D + delay_emb_B_D
                adaln_lora_B_T_3D = adaln_lora_B_T_3D + delay_emb_B_3D

            t_embedding_B_T_D = self.t_embedding_norm(t_embedding_B_T_D)

        # These tensors are diagnostic state, not model outputs.  Keeping the
        # module mutations in a compiled inference graph makes them escape as
        # extra graph outputs and can prevent CUDA-graph-oriented execution.
        # Preserve the existing eager/training behavior while keeping the
        # fixed-shape inference graph side-effect free.
        if not torch.compiler.is_compiling():
            affline_scale_log_info = {}
            affline_scale_log_info["t_embedding_B_T_D"] = t_embedding_B_T_D.detach()
            self.affline_scale_log_info = affline_scale_log_info
            self.affline_emb = t_embedding_B_T_D
            self.crossattn_emb = crossattn_emb

        if extra_pos_emb_B_T_H_W_D_or_T_H_W_B_D is not None:
            assert x_B_T_H_W_D.shape == extra_pos_emb_B_T_H_W_D_or_T_H_W_B_D.shape, (
                f"{x_B_T_H_W_D.shape} != {extra_pos_emb_B_T_H_W_D_or_T_H_W_B_D.shape}"
            )

        B, T, H, W, D = x_B_T_H_W_D.shape

        intermediate_features_outputs = []
        for i, block in enumerate(self.blocks):
            x_B_T_H_W_D = block(
                x_B_T_H_W_D,
                t_embedding_B_T_D,
                context_input,
                rope_emb_L_1_1_D=rope_emb_L_1_1_D,
                adaln_lora_B_T_3D=adaln_lora_B_T_3D,
                extra_per_block_pos_emb=extra_pos_emb_B_T_H_W_D_or_T_H_W_B_D,
            )
            if intermediate_feature_ids and i in intermediate_feature_ids:
                x_reshaped_for_disc = rearrange(x_B_T_H_W_D, "b tp hp wp d -> b (tp hp wp) d")
                intermediate_features_outputs.append(x_reshaped_for_disc)

        x_B_T_H_W_O = self.final_layer(x_B_T_H_W_D, t_embedding_B_T_D, adaln_lora_B_T_3D=adaln_lora_B_T_3D)
        x_B_C_Tt_Hp_Wp = self.unpatchify(x_B_T_H_W_O)
        if intermediate_feature_ids:
            if len(intermediate_features_outputs) != len(intermediate_feature_ids):
                log.warning(
                    f"Collected {len(intermediate_features_outputs)} intermediate features, "
                    f"but expected {len(intermediate_feature_ids)}. "
                    f"Requested IDs: {intermediate_feature_ids}"
                )
            return x_B_C_Tt_Hp_Wp, intermediate_features_outputs

        return x_B_C_Tt_Hp_Wp


class DreamDojoActionConditionedMinimalV1LVGDiT(ActionConditionedMinimalV1LVGDiT):
    """Faithful upstream action cross-attention for DreamDojo union actions.

    The dataset keeps DreamDojo's checkpoint-compatible ``[B, 4, 384]`` union
    tensor.  Only the six reserved MetaWorld ``[action, valid]`` slots are
    restored before delegating to the upstream per-slot action encoder.
    """

    def __init__(self, *args, **kwargs):
        self_attention_mode = kwargs.pop("self_attention_mode", FULL_SELF_ATTENTION_MODE)
        validate_dreamdojo_self_attention_mode(self_attention_mode)
        if self_attention_mode in {
            VLASH_PREFIX_CAUSAL_FLEX_V1,
            VLASH_PREFIX_CAUSAL_FLEX_K1_ISO_V1,
            VLASH_K6_SHARED_ACTION_EXACT_V1,
        }:
            sac_config = kwargs.get("sac_config")
            sac_mode = None if sac_config is None else str(sac_config.mode)
            if sac_mode != CheckpointMode.BLOCK_WISE.value:
                raise ValueError(
                    f"{self_attention_mode} requires "
                    "sac_config.mode=block_wise because PyTorch 2.7 FlexAttention "
                    "is incompatible with selective checkpoint dispatch; "
                    f"got {sac_mode!r}"
                )
        if (
            self_attention_mode
            in {
                VLASH_PREFIX_CAUSAL_FLEX_K1_ISO_V1,
                VLASH_K6_SHARED_ACTION_EXACT_V1,
            }
            and kwargs.get("extra_image_context_dim") is not None
        ):
            raise ValueError(
                f"{self_attention_mode} does not support extra image context"
            )
        if (
            self_attention_mode == VLASH_K6_SHARED_ACTION_EXACT_V1
            and kwargs.get("extra_per_block_abs_pos_emb", False)
        ):
            raise ValueError(
                f"{VLASH_K6_SHARED_ACTION_EXACT_V1} requires "
                "extra_per_block_abs_pos_emb=False so all futures reuse K1 t1 position semantics"
            )
        action_dim = int(kwargs.setdefault("action_dim", METAWORLD_ACTION_SLOT_DIM))
        num_action_per_chunk = int(
            kwargs.setdefault(
                "num_action_per_chunk", DREAMDOJO_METAWORLD_ACTION_CHUNK_LEN
            )
        )
        expected = (
            METAWORLD_ACTION_SLOT_DIM,
            DREAMDOJO_METAWORLD_ACTION_CHUNK_LEN,
        )
        if (action_dim, num_action_per_chunk) != expected:
            raise ValueError(
                "DreamDojo MetaWorld cross-attention requires "
                f"(action_dim, num_action_per_chunk)={expected}, got "
                f"{(action_dim, num_action_per_chunk)}"
            )
        super().__init__(*args, **kwargs)
        self._self_attention_mode = self_attention_mode
        self._conditioning_isolated = (
            self_attention_mode
            in {
                VLASH_PREFIX_CAUSAL_FLEX_K1_ISO_V1,
                VLASH_K6_SHARED_ACTION_EXACT_V1,
            }
        )
        install_dreamdojo_self_attention_mode(
            self,
            self_attention_mode,
            action_context_tokens=self._num_action_slots,
        )

    def _project_crossattn_for_batch(
        self, crossattn_emb: torch.Tensor, *, batch_size: int
    ) -> torch.Tensor:
        if crossattn_emb.ndim != 3:
            raise ValueError(
                "DreamDojo CR1 embedding must have shape [batch, tokens, channels], "
                f"got {tuple(crossattn_emb.shape)}"
            )
        source_batch = int(crossattn_emb.shape[0])
        if source_batch not in {1, batch_size}:
            raise ValueError(
                f"DreamDojo CR1 batch must be 1 or {batch_size}, got {source_batch}"
            )
        projected = super()._project_crossattn_for_batch(
            crossattn_emb, batch_size=source_batch
        )
        if source_batch == 1 and batch_size != 1:
            projected = projected.expand(batch_size, -1, -1)
        return projected

    def _reset_action_conditioning_parameters(self) -> None:
        super()._reset_action_conditioning_parameters()
        if not hasattr(self, "delay_embedder_B_D"):
            return
        # The released DreamDojo checkpoint has no explicit delay MLP.  Keep
        # delay conditioning an exact no-op until its output heads learn, while
        # still allowing gradients into fc2 on the first optimizer step.
        for embedder in (self.delay_embedder_B_D, self.delay_embedder_B_3D):
            nn.init.zeros_(embedder.fc2.weight)
            if embedder.fc2.bias is not None:
                nn.init.zeros_(embedder.fc2.bias)

    def _encode_action_prefix(self, action: torch.Tensor) -> torch.Tensor:
        slots = restore_structured_action_slots(action)
        action_context = super()._encode_action_prefix(slots)
        if self._self_attention_mode != VLASH_K6_SHARED_ACTION_EXACT_V1:
            return action_context

        valid_mask = slots[..., -1]
        if slots.shape[1] != VLASH_K6_BRANCHES:
            raise ValueError(
                f"K6 requires {VLASH_K6_BRANCHES} action slots, got {slots.shape[1]}"
            )
        if not torch.all(valid_mask == 1):
            raise ValueError("K6 shared action input must contain six valid actions A1..A6")
        pad_context = (
            self.action_context_pad_token.type_as(action_context)
            + self.action_context_type_embedding.type_as(action_context)
        ).expand(action_context.shape[0], VLASH_K6_BRANCHES, -1)
        return torch.cat((action_context, pad_context), dim=1)


class ActionChunkConditionedMinimalV1LVGDiT(MiniTrainDIT):
    def __init__(self, *args, timestep_scale: float = 1.0, **kwargs):
        assert "in_channels" in kwargs, "in_channels must be provided"
        kwargs["in_channels"] += 1  # Add 1 for the condition mask

        action_dim = kwargs.get("action_dim", 10 * 8)
        if "action_dim" in kwargs:
            del kwargs["action_dim"]

        self._num_action_per_latent_frame = kwargs.get("temporal_compression_ratio", 4)
        if "temporal_compression_ratio" in kwargs:
            del kwargs["temporal_compression_ratio"]

        if "num_action_per_chunk" in kwargs:
            del kwargs["num_action_per_chunk"]

        self._use_delay_scalar_conditioning = kwargs.pop("use_delay_scalar_conditioning", True)
        self._structured_conditioning_mode = kwargs.pop("structured_conditioning_mode", "none")
        self._structured_conditioning_hidden_dim = kwargs.pop("structured_conditioning_hidden_dim", 256)
        if self._structured_conditioning_mode not in STRUCTURED_CONDITIONING_MODES:
            choices = ", ".join(sorted(STRUCTURED_CONDITIONING_MODES))
            raise ValueError(
                f"Unsupported structured conditioning mode {self._structured_conditioning_mode!r}; "
                f"expected one of: {choices}"
            )
        crossattn_emb_channels = kwargs.get("crossattn_emb_channels", 1024)

        self._hidden_dim_in_action_embedder = kwargs.get("hidden_dim_in_action_embedder", None)
        if "hidden_dim_in_action_embedder" in kwargs:
            del kwargs["hidden_dim_in_action_embedder"]

        # NOTE: this is not used in the original code, but we need it for the rectified flow model
        self.timestep_scale = timestep_scale

        super().__init__(*args, **kwargs)

        if self._hidden_dim_in_action_embedder is None:
            self._hidden_dim_in_action_embedder = self.model_channels * 4

        log.info(f"hidden_dim_in_action_embedder: {self._hidden_dim_in_action_embedder}")

        # add action embedding
        self.action_embedder_B_D = Mlp(
            in_features=action_dim * self._num_action_per_latent_frame,
            hidden_features=self._hidden_dim_in_action_embedder,
            out_features=self.model_channels,
            act_layer=lambda: nn.GELU(approximate="tanh"),
            drop=0,
        )
        self.action_embedder_B_3D = Mlp(
            in_features=action_dim * self._num_action_per_latent_frame,
            hidden_features=self._hidden_dim_in_action_embedder,
            out_features=self.model_channels * 3,
            act_layer=lambda: nn.GELU(approximate="tanh"),
            drop=0,
        )
        if self._use_delay_scalar_conditioning:
            self.delay_embedder_B_D = Mlp(
                in_features=DELAY_SCALAR_DIM,
                hidden_features=self._hidden_dim_in_action_embedder,
                out_features=self.model_channels,
                act_layer=lambda: nn.GELU(approximate="tanh"),
                drop=0,
            )
            self.delay_embedder_B_3D = Mlp(
                in_features=DELAY_SCALAR_DIM,
                hidden_features=self._hidden_dim_in_action_embedder,
                out_features=self.model_channels * 3,
                act_layer=lambda: nn.GELU(approximate="tanh"),
                drop=0,
            )

        # This is an additive research path.  ``none`` creates no parameters,
        # so the historical state dict and forward computation stay unchanged.
        self.structured_action_conditioner = None
        if self._structured_conditioning_mode != "none":
            self.structured_action_conditioner = StructuredActionConditioner(
                model_dim=self.model_channels,
                context_dim=crossattn_emb_channels,
                hidden_dim=self._structured_conditioning_hidden_dim,
                mode=self._structured_conditioning_mode,
            )

    def init_weights(self):
        """Initialize base weights and materialize the additive zero-init path."""

        super().init_weights()
        # ``MiniTrainDIT.__init__`` calls this method before ActionChunk's own
        # modules exist.  The second call after meta ``to_empty`` reaches here
        # and is essential for parameters absent from the legacy checkpoint.
        structured_conditioner = getattr(self, "structured_action_conditioner", None)
        if structured_conditioner is not None:
            structured_conditioner.reset_parameters()

    def forward(
        self,
        x_B_C_T_H_W: torch.Tensor,
        timesteps_B_T: torch.Tensor,
        crossattn_emb: torch.Tensor,
        condition_video_input_mask_B_C_T_H_W: Optional[torch.Tensor] = None,
        fps: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
        data_type: Optional[DataType] = DataType.VIDEO,
        img_context_emb: Optional[torch.Tensor] = None,
        action: Optional[torch.Tensor] = None,
        delay_scalar: Optional[torch.Tensor] = None,
        intermediate_feature_ids: Optional[List[int]] = None,
        **kwargs,
    ) -> torch.Tensor | List[torch.Tensor] | Tuple[torch.Tensor, List[torch.Tensor]]:
        del kwargs

        if data_type == DataType.VIDEO:
            x_B_C_T_H_W = torch.cat([x_B_C_T_H_W, condition_video_input_mask_B_C_T_H_W.type_as(x_B_C_T_H_W)], dim=1)
        else:
            B, _, T, H, W = x_B_C_T_H_W.shape
            x_B_C_T_H_W = torch.cat(
                [x_B_C_T_H_W, torch.zeros((B, 1, T, H, W), dtype=x_B_C_T_H_W.dtype, device=x_B_C_T_H_W.device)], dim=1
            )

        timesteps_B_T = timesteps_B_T * self.timestep_scale

        # calculate action embedding
        assert action is not None, "action must be provided"
        structured_residuals = None
        if self.structured_action_conditioner is not None:
            structured_residuals = self.structured_action_conditioner(action, delay_scalar)

        num_actions = action.shape[1]
        action = rearrange(action, "b t d -> b 1 (t d)")
        action = rearrange(action, "b 1 (t d) -> b t d", t=num_actions // self._num_action_per_latent_frame)
        action_emb_B_D = self.action_embedder_B_D(action)
        action_emb_B_3D = self.action_embedder_B_3D(action)
        if self._use_delay_scalar_conditioning:
            assert delay_scalar is not None, "delay_scalar must be provided"
            if delay_scalar.ndim == 1:
                delay_scalar = delay_scalar.unsqueeze(1)
            if delay_scalar.ndim == 2:
                delay_scalar = delay_scalar.unsqueeze(1)
            delay_emb_B_D = self.delay_embedder_B_D(delay_scalar)
            delay_emb_B_3D = self.delay_embedder_B_3D(delay_scalar)

        zero_pad_action_emb_B_D = torch.zeros_like(action_emb_B_D[:, :1, :], device=action_emb_B_D.device)
        zero_pad_action_emb_B_3D = torch.zeros_like(action_emb_B_3D[:, :1, :], device=action_emb_B_3D.device)

        action_emb_B_D = torch.cat([zero_pad_action_emb_B_D, action_emb_B_D], dim=1)
        action_emb_B_3D = torch.cat([zero_pad_action_emb_B_3D, action_emb_B_3D], dim=1)

        assert isinstance(data_type, DataType), (
            f"Expected DataType, got {type(data_type)}. We need discuss this flag later."
        )
        x_B_T_H_W_D, rope_emb_L_1_1_D, extra_pos_emb_B_T_H_W_D_or_T_H_W_B_D = self.prepare_embedded_sequence(
            x_B_C_T_H_W,
            fps=fps,
            padding_mask=padding_mask,
        )

        crossattn_emb = self.project_crossattn_embedding(crossattn_emb)

        if structured_residuals is not None:
            # Reuse the final projected CR1 token instead of extending the
            # sequence, preserving the pretrained attention layout exactly.
            crossattn_emb = add_residual_to_last_context_token(
                crossattn_emb,
                structured_residuals.crossattn_context,
            )

        if img_context_emb is not None:
            assert self.extra_image_context_dim is not None, (
                "extra_image_context_dim must be set if img_context_emb is provided"
            )
            img_context_emb = self.img_context_proj(img_context_emb)
            context_input = (crossattn_emb, img_context_emb)
        else:
            context_input = crossattn_emb

        with amp.autocast("cuda", enabled=self.use_wan_fp32_strategy, dtype=torch.float32):
            if timesteps_B_T.ndim == 1:
                timesteps_B_T = timesteps_B_T.unsqueeze(1)
            t_embedding_B_T_D, adaln_lora_B_T_3D = self.t_embedder(timesteps_B_T)

            t_embedding_B_T_D = t_embedding_B_T_D + action_emb_B_D
            adaln_lora_B_T_3D = adaln_lora_B_T_3D + action_emb_B_3D
            if self._use_delay_scalar_conditioning:
                t_embedding_B_T_D = t_embedding_B_T_D + delay_emb_B_D
                adaln_lora_B_T_3D = adaln_lora_B_T_3D + delay_emb_B_3D

            if structured_residuals is not None:
                # The first latent is the observed/conditioning frame.  Keep
                # the structured residual confined to the final future latent.
                t_embedding_B_T_D = add_residual_to_last_latent(
                    t_embedding_B_T_D,
                    structured_residuals.adaln_d,
                )
                adaln_lora_B_T_3D = add_residual_to_last_latent(
                    adaln_lora_B_T_3D,
                    structured_residuals.adaln_3d,
                )

            t_embedding_B_T_D = self.t_embedding_norm(t_embedding_B_T_D)

        # for logging purpose
        affline_scale_log_info = {}
        affline_scale_log_info["t_embedding_B_T_D"] = t_embedding_B_T_D.detach()
        self.affline_scale_log_info = affline_scale_log_info
        self.affline_emb = t_embedding_B_T_D
        self.crossattn_emb = crossattn_emb

        if extra_pos_emb_B_T_H_W_D_or_T_H_W_B_D is not None:
            assert x_B_T_H_W_D.shape == extra_pos_emb_B_T_H_W_D_or_T_H_W_B_D.shape, (
                f"{x_B_T_H_W_D.shape} != {extra_pos_emb_B_T_H_W_D_or_T_H_W_B_D.shape}"
            )

        B, T, H, W, D = x_B_T_H_W_D.shape

        intermediate_features_outputs = []
        for i, block in enumerate(self.blocks):
            x_B_T_H_W_D = block(
                x_B_T_H_W_D,
                t_embedding_B_T_D,
                context_input,
                rope_emb_L_1_1_D=rope_emb_L_1_1_D,
                adaln_lora_B_T_3D=adaln_lora_B_T_3D,
                extra_per_block_pos_emb=extra_pos_emb_B_T_H_W_D_or_T_H_W_B_D,
            )
            if intermediate_feature_ids and i in intermediate_feature_ids:
                x_reshaped_for_disc = rearrange(x_B_T_H_W_D, "b tp hp wp d -> b (tp hp wp) d")
                intermediate_features_outputs.append(x_reshaped_for_disc)

        x_B_T_H_W_O = self.final_layer(x_B_T_H_W_D, t_embedding_B_T_D, adaln_lora_B_T_3D=adaln_lora_B_T_3D)
        x_B_C_Tt_Hp_Wp = self.unpatchify(x_B_T_H_W_O)
        if intermediate_feature_ids:
            if len(intermediate_features_outputs) != len(intermediate_feature_ids):
                log.warning(
                    f"Collected {len(intermediate_features_outputs)} intermediate features, "
                    f"but expected {len(intermediate_feature_ids)}. "
                    f"Requested IDs: {intermediate_feature_ids}"
                )
            return x_B_C_Tt_Hp_Wp, intermediate_features_outputs

        return x_B_C_Tt_Hp_Wp
