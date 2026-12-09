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

from __future__ import annotations

import importlib
import os
import pathlib
import sys
import time
import types
from typing import Optional

import torch
import torch.distributed as distributed

from cosmos_predict2._src.predict2.tokenizers.interface import VideoTokenizerInterface

_METAWORLD_ROOT = pathlib.Path(__file__).resolve().parents[5]
_DEFAULT_LIGHTX2V_ROOT = str(_METAWORLD_ROOT / "LightX2V")
_DEFAULT_LIGHTVAE_PTH = str(_METAWORLD_ROOT / "checkpoints" / "lightx2v" / "lightvaew2_1.pth")


def _import_lightx2v_wan_vae(lightx2v_root: Optional[str] = None):
    try:
        from lightx2v.models.video_encoders.hf.wan.vae import WanVAE as LightX2VWanVAE

        return LightX2VWanVAE
    except ModuleNotFoundError as exc:
        root = pathlib.Path(lightx2v_root or _DEFAULT_LIGHTX2V_ROOT)
        if root.exists():
            package_dir = root / "lightx2v"
            if not package_dir.exists():
                raise ModuleNotFoundError(
                    f"Invalid lightx2v_root: {root}. Expected directory: {package_dir}"
                ) from exc

            if str(root) not in sys.path:
                sys.path.insert(0, str(root))

            # Avoid executing lightx2v/__init__.py, which imports many optional
            # runners/dependencies unrelated to WanVAE (e.g. torchaudio).
            sys.modules.pop("lightx2v", None)
            for name in list(sys.modules.keys()):
                if name.startswith("lightx2v."):
                    sys.modules.pop(name, None)
            ns_pkg = types.ModuleType("lightx2v")
            ns_pkg.__path__ = [str(package_dir)]
            ns_pkg.__file__ = str(package_dir / "__init__.py")
            sys.modules["lightx2v"] = ns_pkg

            from lightx2v_platform.base import global_var as lightx2v_global_var
            from lightx2v_platform.base.base import check_ai_device, init_ai_device

            if not isinstance(lightx2v_global_var.AI_DEVICE, str) or not lightx2v_global_var.AI_DEVICE:
                init_ai_device("cuda")
                check_ai_device("cuda")

            module = importlib.import_module("lightx2v.models.video_encoders.hf.wan.vae")
            return module.WanVAE
        raise ModuleNotFoundError(
            "Failed to import lightx2v. Set PYTHONPATH to include LightX2V repo root "
            "or pass `lightx2v_root` in tokenizer config."
        ) from exc


class Wan2pt1LightVAEInterface(VideoTokenizerInterface):
    def __init__(self, chunk_duration: int = 81, load_mean_std: bool = False, **kwargs):
        # Keep parameter for API compatibility with Wan2pt1VAEInterface.
        del load_mean_std
        self.keep_decoder_cache = kwargs.get("keep_decoder_cache", False)
        self.keep_encoder_cache = kwargs.get("keep_encoder_cache", False)
        self.cp_initialized = False
        self.chunk_duration = chunk_duration
        self.use_batched_vae = kwargs.get("use_batched_vae", True)
        self._warned_parallel_fallback = False

        lightx2v_root = kwargs.get("lightx2v_root", None)
        LightX2VWanVAE = _import_lightx2v_wan_vae(lightx2v_root)

        self.model = LightX2VWanVAE(
            dtype=torch.bfloat16,
            device=kwargs.get("device", "cuda"),
            vae_path=kwargs.get("vae_pth", _DEFAULT_LIGHTVAE_PTH),
            parallel=kwargs.get("is_parallel", False),
            use_2d_split=kwargs.get("use_2d_split", True),
            load_from_rank0=kwargs.get("load_from_rank0", False),
            use_lightvae=True,
        )

    def _can_use_batched_vae(self) -> bool:
        if not self.use_batched_vae:
            return False
        if getattr(self.model, "parallel", False):
            if not self._warned_parallel_fallback:
                print(
                    "[warn] use_batched_vae=True but LightX2V parallel=True. "
                    "Falling back to legacy per-sample path."
                )
                self._warned_parallel_fallback = True
            return False
        return True

    @staticmethod
    def _ensure_5d(x: torch.Tensor, name: str) -> torch.Tensor:
        if x.ndim == 5:
            return x
        if x.ndim == 4:
            return x.unsqueeze(0)
        raise ValueError(f"Unexpected {name} shape: {x.shape}")

    def initialize_context_parallel(self, cp_group: distributed.ProcessGroup, cp_grid_shape: tuple[int, int]) -> None:
        assert self.cp_initialized is False
        if hasattr(self.model, "_initialize_context_parallel"):
            self.cp_initialized = True
            self.model._initialize_context_parallel(cp_group, cp_grid_shape)

    @property
    def dtype(self):
        return self.model.dtype

    def reset_dtype(self):
        pass

    def clear_cache(self):
        if hasattr(self.model, "model") and hasattr(self.model.model, "clear_cache"):
            self.model.model.clear_cache()

    def encode(self, state: torch.Tensor) -> torch.Tensor:
        input_dtype = state.dtype
        state = state.to(dtype=self.dtype)
        if state.ndim == 5 and self._can_use_batched_vae():
            latent = self.model.model.encode(state, self.model.scale)
            latent = self._ensure_5d(latent, "latent")
            return latent.to(input_dtype)
        if state.ndim == 5 and state.shape[0] > 1:
            # LightX2V WanVAE expects single-sample input; batch over samples explicitly.
            latent = torch.stack(
                [self.model.encode(state[i : i + 1], world_size_h=None, world_size_w=None) for i in range(state.shape[0])],
                dim=0,
            )
        else:
            latent = self.model.encode(state, world_size_h=None, world_size_w=None)
        return latent.to(input_dtype)

    def encode_first_frame(self, state: torch.Tensor) -> torch.Tensor:
        """Encode one causal prefix frame without constructing throwaway caches."""
        if state.ndim != 5 or state.shape[2] != 1 or not self._can_use_batched_vae():
            return self.encode(state)

        input_dtype = state.dtype
        state = state.to(dtype=self.dtype)
        core = self.model.model
        encoded = core.encoder(state, feat_cache=None)
        mean, _ = core.conv1(encoded).chunk(2, dim=1)
        scale = self.model.scale
        if isinstance(scale[0], torch.Tensor):
            mean = (mean - scale[0].view(1, core.z_dim, 1, 1, 1)) * scale[1].view(
                1, core.z_dim, 1, 1, 1
            )
        else:
            mean = (mean - scale[0]) * scale[1]
        return mean.to(input_dtype)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        input_dtype = latent.dtype
        latent = latent.to(dtype=self.dtype).contiguous()
        if latent.ndim == 5 and self._can_use_batched_vae():
            device = latent.device
            debug_timing = os.environ.get("WM4VLA_DEBUG_TIMING", "0") == "1"
            if debug_timing and device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            recon = self.model.model.decode(latent, self.model.scale).clamp_(-1, 1)
            if debug_timing and device.type == "cuda":
                torch.cuda.synchronize(device)
            t1 = time.perf_counter()
            if debug_timing:
                print(f"[LightVAE decode timing] batched_5d_s={t1 - t0:.4f}")
            recon = self._ensure_5d(recon, "reconstruction")
            return recon.to(input_dtype)
        if latent.ndim == 5 and latent.shape[0] > 1:
            # LightX2V WanVAE decode accepts [C, T, H, W], so decode each sample.
            recon_list = []
            decode_times_s = []
            device = latent.device
            debug_timing = os.environ.get("WM4VLA_DEBUG_TIMING", "0") == "1"
            for i in range(latent.shape[0]):
                if debug_timing and device.type == "cuda":
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                recon_i = self.model.decode(latent[i].contiguous())
                if debug_timing and device.type == "cuda":
                    torch.cuda.synchronize(device)
                t1 = time.perf_counter()
                decode_times_s.append(t1 - t0)
                if isinstance(recon_i, list):
                    assert len(recon_i) == 1, "Assuming batch_size=1 was used"
                    recon_i = recon_i[0].unsqueeze(0)
                if recon_i.ndim == 4:
                    recon_i = recon_i.unsqueeze(0)
                recon_list.append(recon_i)
            recon = torch.cat(recon_list, dim=0)
            if debug_timing:
                print(
                    "[LightVAE decode timing] "
                    + " ".join(f"sample{i}_s={t:.4f}" for i, t in enumerate(decode_times_s))
                    + f" total_s={sum(decode_times_s):.4f}"
                )
        else:
            recon = self.model.decode(latent)
            if isinstance(recon, list):
                # torch.export can return list when batch_size=1.
                assert len(recon) == 1, "Assuming batch_size=1 was used"
                recon = recon[0].unsqueeze(0)
        return recon.to(input_dtype)

    def decode_first_prediction(self, latent: torch.Tensor) -> torch.Tensor:
        """Decode frame 0 and the first causal prediction from a T=2 latent."""
        if (
            latent.ndim != 5
            or latent.shape[2] != 2
            or not self._can_use_batched_vae()
            or getattr(self.model, "parallel", False)
        ):
            raise ValueError("decode_first_prediction requires a non-parallel batched T=2 latent")

        input_dtype = latent.dtype
        latent = latent.to(dtype=self.dtype).contiguous()
        core = self.model.model
        scale = self.model.scale
        if isinstance(scale[0], torch.Tensor):
            latent = latent / scale[1].view(1, core.z_dim, 1, 1, 1) + scale[0].view(
                1, core.z_dim, 1, 1, 1
            )
        else:
            latent = latent / scale[1] + scale[0]

        core.clear_decode_cache()
        try:
            projected = core.conv2(latent)
            core._conv_idx = [0]
            frame_zero = core.decoder(
                projected[:, :, :1],
                feat_cache=core._feat_map,
                feat_idx=core._conv_idx,
            )
            primed_cache_count = core._conv_idx[0]

            core._conv_idx = [0]
            caches = core._feat_map
            cache_index = core._conv_idx

            def final_residual(block, x: torch.Tensor) -> torch.Tensor:
                shortcut = block.shortcut(x)
                for layer in block.residual:
                    if layer.__class__.__name__ == "CausalConv3d":
                        x = layer(x, caches[cache_index[0]])
                        cache_index[0] += 1
                    else:
                        x = layer(x)
                return x + shortcut

            def first_temporal_resample(layer, x: torch.Tensor) -> torch.Tensor:
                marker = caches[cache_index[0]]
                if not isinstance(marker, str) or marker != "Rep":
                    raise RuntimeError("Expected a primed temporal-upsample cache marker")
                batch, channels, frames, height, width = x.shape
                x = layer.time_conv(x)
                cache_index[0] += 1
                x = x.reshape(batch, 2, channels, frames, height, width)[:, 0]
                frames = x.shape[2]
                x = x.permute(0, 2, 1, 3, 4).reshape(batch * frames, channels, height, width)
                x = layer.resample(x)
                _, output_channels, output_height, output_width = x.shape
                return x.reshape(
                    batch, frames, output_channels, output_height, output_width
                ).permute(0, 2, 1, 3, 4)

            decoder = core.decoder
            frame_one = decoder.conv1(projected[:, :, 1:2], caches[cache_index[0]])
            cache_index[0] += 1
            for layer in decoder.middle:
                if hasattr(layer, "residual") and hasattr(layer, "shortcut"):
                    frame_one = final_residual(layer, frame_one)
                else:
                    frame_one = layer(frame_one)
            for layer in decoder.upsamples:
                if hasattr(layer, "residual") and hasattr(layer, "shortcut"):
                    frame_one = final_residual(layer, frame_one)
                elif getattr(layer, "mode", None) == "upsample3d":
                    frame_one = first_temporal_resample(layer, frame_one)
                else:
                    frame_one = layer(frame_one)
            for layer in decoder.head:
                if layer.__class__.__name__ == "CausalConv3d":
                    frame_one = layer(frame_one, caches[cache_index[0]])
                    cache_index[0] += 1
                else:
                    frame_one = layer(frame_one)
            if cache_index[0] != primed_cache_count:
                raise RuntimeError(
                    f"Decoder cache traversal ended at {cache_index[0]}, expected {primed_cache_count}"
                )
        finally:
            core.clear_decode_cache()

        return torch.cat((frame_zero, frame_one), dim=2).clamp_(-1, 1).to(input_dtype)

    def get_latent_num_frames(self, num_pixel_frames: int) -> int:
        return 1 + (num_pixel_frames - 1) // 4

    def get_pixel_num_frames(self, num_latent_frames: int) -> int:
        return (num_latent_frames - 1) * 4 + 1

    @property
    def spatial_compression_factor(self):
        return 8

    @property
    def temporal_compression_factor(self):
        return 4

    @property
    def pixel_chunk_duration(self):
        return self.chunk_duration

    @property
    def latent_chunk_duration(self):
        return self.get_latent_num_frames(self.chunk_duration)

    @property
    def latent_ch(self):
        return 16

    @property
    def spatial_resolution(self):
        return 512

    @property
    def name(self):
        return "wan2pt1_lightvae_tokenizer"
