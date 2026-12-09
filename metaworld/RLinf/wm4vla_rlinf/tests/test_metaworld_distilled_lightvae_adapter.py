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

from __future__ import annotations

import numpy as np
import pytest
import torch
from wm4vla_rlinf.adapters.metaworld_distilled_lightvae import (
    MetaWorldDreamDojoDistilledLightVAEWorldModel,
    MetaWorldDistilledLightVAEWorldModel,
    _build_lightvae_experiment_opts,
    _build_metaworld_model_contract_opts,
    _normalize_t5_cache_entry,
    _pack_dreamdojo_union_action,
)


class _FakeDistilledModel:
    def __init__(self):
        self.batch = None
        self.sample_kwargs = None
        self.sample_calls = 0
        self.training = False
        self.tokenizer = _FakeTokenizer()
        self.net = _FakeNet()
        self.denoiser_nets = {"student": self.net}

    def generate_samples_from_batch(self, data_batch, **kwargs):
        self.batch = data_batch
        self.sample_kwargs = kwargs
        self.sample_calls += 1
        return torch.zeros((1,), dtype=torch.float32)

    def decode(self, _latents):
        return torch.zeros((1, 3, 5, 256, 256), dtype=torch.float32)


class _FakeTokenizer:
    spatial_compression_factor = 8

    @staticmethod
    def get_latent_num_frames(pixel_frames):
        assert pixel_frames == 5
        return 2


class _FakeNet:
    patch_temporal = 1
    patch_spatial = 2
    _action_slot_dim = 5
    _num_action_slots = 8


def _build_adapter(
    tmp_path,
    model,
    *,
    num_steps=2,
    posttrain_acceleration=None,
):
    return MetaWorldDistilledLightVAEWorldModel(
        checkpoint_path="/unused/model_ema_bf16.pt",
        distill_wm_root=str(tmp_path),
        lightvae_pth="/unused/lightvae.safetensors",
        lightx2v_root=str(tmp_path),
        image_size=256,
        fps=80.0,
        action_dim=4,
        max_delay=8,
        num_steps=num_steps,
        posttrain_acceleration=posttrain_acceleration,
        device="cpu",
        require_cuda=False,
        model=model,
    )


def test_metaworld_adapter_builds_single_view_batch(tmp_path):
    fake_model = _FakeDistilledModel()
    adapter = _build_adapter(tmp_path, fake_model)
    image = np.full((480, 480, 3), 31, dtype=np.uint8)
    action = np.arange(8, dtype=np.float32).reshape(2, 4)

    pred = adapter.predict_for_eval(
        image=image,
        action=action,
        inference_delay=2,
        task_description="push the puck",
        seed=123,
    )

    assert pred.shape == image.shape
    assert pred.dtype == np.uint8
    assert fake_model.sample_kwargs == {"n_sample": 1, "seed": 123, "num_steps": 2}
    assert adapter._acceleration_config.enabled is False
    assert adapter._acceleration.sample_kwargs == {}

    batch = fake_model.batch
    assert batch["video"].shape == (1, 3, 5, 256, 256)
    assert batch["video"].dtype == torch.uint8
    assert batch["t5_text_embeddings"].shape == (1, 512, 1024)
    assert torch.count_nonzero(batch["t5_text_embeddings"].float()) == 0

    packed_action = batch["action"].float().cpu().numpy()
    assert packed_action.shape == (1, 8, 5)
    np.testing.assert_allclose(packed_action[0, :2, :4], action)
    np.testing.assert_allclose(packed_action[0, :2, 4], np.ones(2))
    np.testing.assert_allclose(packed_action[0, 2:, :], np.zeros((6, 5)))

    delay_scalar = batch["delay_scalar"].float().cpu().numpy()
    np.testing.assert_allclose(
        delay_scalar,
        np.asarray([[1.0 / 7.0]], dtype=np.float32),
        rtol=3e-3,
    )


def test_metaworld_adapter_rejects_invalid_delay(tmp_path):
    adapter = _build_adapter(tmp_path, _FakeDistilledModel())
    image = np.zeros((256, 256, 3), dtype=np.uint8)
    action = np.zeros((1, 4), dtype=np.float32)

    with pytest.raises(ValueError, match="D=0"):
        adapter.predict_for_eval(image, action, inference_delay=0)

    with pytest.raises(ValueError, match=r"\[1, 8\]"):
        adapter.predict_for_eval(image, action, inference_delay=9)


def test_metaworld_adapter_rejects_injected_action_contract_drift(tmp_path):
    fake_model = _FakeDistilledModel()
    fake_model.net._num_action_slots = 6

    with pytest.raises(RuntimeError, match=r"expected \(5, 8\), got \(5, 6\)"):
        _build_adapter(tmp_path, fake_model)


def test_accelerated_adapter_passes_student_single_step_kwargs(tmp_path):
    fake_model = _FakeDistilledModel()
    adapter = _build_adapter(
        tmp_path,
        fake_model,
        num_steps=1,
        posttrain_acceleration={
            "enabled": True,
            "compile_net": "none",
            "compile_fullgraph": False,
            "compile_compatible_rmsnorm": False,
            "compile_compatible_rope": False,
            "precompute_rope_cos_sin": False,
            "disable_sac": False,
            "encode_conditional_prefix_only": False,
            "decode_first_prediction_only": False,
            "precompute_t5_prefix_kv": False,
            "single_step_fastpath": True,
            "warmup_requests": 0,
            "verify_fastpaths": False,
            "strict_t5_embeddings": False,
            "debug_timing": False,
        },
    )
    image = np.zeros((256, 256, 3), dtype=np.uint8)
    action = np.zeros((1, 4), dtype=np.float32)

    adapter.predict_for_eval(
        image=image,
        action=action,
        inference_delay=1,
        task_description="uncached prompt",
        seed=17,
    )

    assert fake_model.sample_calls == 1
    assert fake_model.sample_kwargs == {
        "n_sample": 1,
        "seed": 17,
        "num_steps": 1,
        "net_type": "student",
        "single_step_fast_path": True,
    }


def test_lightvae_experiment_opts_include_metaworld_overrides():
    opts = _build_lightvae_experiment_opts(
        lightvae_pth="/models/lightvae.safetensors",
        lightx2v_root="/repo/LightX2V",
        use_batched_vae=True,
        extra_experiment_opts=["model.foo=bar"],
    )

    assert opts == [
        "tokenizer=wan2pt1_lightvae_tokenizer",
        "+model.config.tokenizer.vae_pth=/models/lightvae.safetensors",
        "model.config.tokenizer.use_batched_vae=true",
        "+model.config.tokenizer.lightx2v_root=/repo/LightX2V",
        "model.foo=bar",
    ]


def test_metaworld_model_contract_opts_pin_checkpoint_shape():
    assert _build_metaworld_model_contract_opts(action_dim=4, max_delay=8) == [
        "++model.config.net.action_dim=5",
        "++model.config.net.num_action_per_chunk=8",
    ]


def test_strict_t5_cache_entry_requires_exact_finite_shape():
    normalized = _normalize_t5_cache_entry(
        "push the puck",
        torch.zeros((512, 1024)),
        strict=True,
    )
    assert normalized.shape == (1, 512, 1024)

    with pytest.raises(ValueError, match=r"must have shape.*\(1, 511, 1024\)"):
        _normalize_t5_cache_entry(
            "push the puck",
            torch.zeros((1, 511, 1024)),
            strict=True,
        )

    non_finite = torch.zeros((1, 512, 1024))
    non_finite[0, 0, 0] = torch.nan
    with pytest.raises(ValueError, match="contains NaN or Inf"):
        _normalize_t5_cache_entry(
            "push the puck",
            non_finite,
            strict=True,
        )


def test_dreamdojo_union_action_packing_preserves_six_slots():
    slots = torch.arange(2 * 6 * 5, dtype=torch.float32).reshape(2, 6, 5)

    packed = _pack_dreamdojo_union_action(slots)

    assert packed.shape == (2, 4, 384)
    torch.testing.assert_close(packed[:, :3, 169:174], slots[:, 0::2])
    torch.testing.assert_close(packed[:, :3, 174:179], slots[:, 1::2])
    assert torch.count_nonzero(packed[:, 3]) == 0
    outside_reserved = packed.clone()
    outside_reserved[:, :3, 169:179] = 0
    assert torch.count_nonzero(outside_reserved) == 0


def test_dreamdojo_adapter_builds_union_action_and_cr1_batch(
    tmp_path,
    monkeypatch,
):
    cr1 = torch.ones((1, 2, 3), dtype=torch.bfloat16)
    monkeypatch.setattr(
        MetaWorldDistilledLightVAEWorldModel,
        "_load_dreamdojo_cr1_embedding",
        staticmethod(lambda _path: cr1),
    )
    fake_model = _FakeDistilledModel()
    adapter = MetaWorldDreamDojoDistilledLightVAEWorldModel(
        checkpoint_path="/unused/model_ema_bf16.pt",
        distill_wm_root=str(tmp_path),
        lightvae_pth="/unused/lightvae.safetensors",
        lightx2v_root=str(tmp_path),
        dreamdojo_cr1_emb_path="/unused/cr1.pt",
        image_size=256,
        fps=80.0,
        num_steps=1,
        device="cpu",
        require_cuda=False,
        model=fake_model,
    )
    image = np.zeros((256, 256, 3), dtype=np.uint8)
    action = np.arange(8, dtype=np.float32).reshape(2, 4)

    adapter.predict_for_eval(
        image=image,
        action=action,
        inference_delay=2,
        task_description="ignored by CR1",
        seed=17,
    )

    batch = fake_model.batch
    assert batch["t5_text_embeddings"].shape == (1, 2, 3)
    torch.testing.assert_close(batch["t5_text_embeddings"], cr1)
    packed = batch["action"].float()
    assert packed.shape == (1, 4, 384)
    expected_slots = torch.zeros((1, 6, 5), dtype=torch.float32)
    expected_slots[0, :2, :4] = torch.from_numpy(action)
    expected_slots[0, :2, 4] = 1
    torch.testing.assert_close(
        packed[:, :3, 169:174],
        expected_slots[:, 0::2],
    )
    torch.testing.assert_close(
        packed[:, :3, 174:179],
        expected_slots[:, 1::2],
    )
    assert torch.count_nonzero(packed[:, 3]) == 0


def test_dreamdojo_adapter_requires_six_delay_slots(tmp_path, monkeypatch):
    monkeypatch.setattr(
        MetaWorldDistilledLightVAEWorldModel,
        "_load_dreamdojo_cr1_embedding",
        staticmethod(lambda _path: torch.ones((1, 2, 3), dtype=torch.bfloat16)),
    )

    with pytest.raises(ValueError, match=r"\(action_dim, max_delay\)=\(4, 6\)"):
        MetaWorldDreamDojoDistilledLightVAEWorldModel(
            checkpoint_path="/unused/model_ema_bf16.pt",
            distill_wm_root=str(tmp_path),
            lightvae_pth="/unused/lightvae.safetensors",
            lightx2v_root=str(tmp_path),
            dreamdojo_cr1_emb_path="/unused/cr1.pt",
            max_delay=8,
            device="cpu",
            require_cuda=False,
            model=_FakeDistilledModel(),
        )
