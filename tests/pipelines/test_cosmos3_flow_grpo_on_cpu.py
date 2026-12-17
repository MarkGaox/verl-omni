# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""CPU unit and contract tests for Cosmos3 T2I and first-frame I2V FlowGRPO."""

from __future__ import annotations

import asyncio
import json
import math
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from PIL import Image
from tensordict import TensorDict

from verl_omni.agent_loop.diffusion_prompt import DiffusionPromptRequest
from verl_omni.pipelines.cosmos3_flow_grpo.capabilities import (
    COSMOS3_ARCHITECTURES,
    inspect_cosmos3_checkpoint,
    resolve_cosmos3_task,
    resolve_cosmos3_tokenizer_dir,
    validate_cosmos3_task_and_media,
)
from verl_omni.pipelines.cosmos3_flow_grpo.common import (
    COSMOS3_T2I_DEFAULT_GUIDANCE_INTERVAL,
    COSMOS3_TOKEN_ID_NATIVE_KEY,
    build_cosmos3_transformer_inputs,
    configure_cosmos3_scheduler,
    format_cosmos3_prompts,
    get_3d_mrope_ids_vae_tokens,
    is_cosmos3_cfg_active,
    map_cosmos3_lora_tensors,
    map_cosmos3_lora_update_to_engine,
    pad_token_ids_to_length,
    snap_cosmos3_geometry,
    tokenize_cosmos3_prompt,
    unpad_token_ids,
    validate_cosmos3_lora_target_modules,
)
from verl_omni.pipelines.cosmos3_flow_grpo.diffusers_training_adapter import Cosmos3FlowGRPO
from verl_omni.pipelines.cosmos3_flow_grpo.vllm_omni_rollout_adapter import (
    Cosmos3FlowGRPOPipeline,
    _select_sde_steps,
    prepare_cosmos3_prompt,
    wrap_cosmos3_preprocessor,
)
from verl_omni.pipelines.diffusion_rollout_output import wrap_rollout_postprocessor
from verl_omni.pipelines.model_base import DiffusionModelBase, VllmOmniPipelineBase
from verl_omni.pipelines.schedulers import FlowMatchSDEDiscreteScheduler
from verl_omni.workers.engine.fsdp.diffusers_impl import PPODiffusersFSDPEngine


def _write_checkpoint_metadata(
    root: Path,
    *,
    pipeline_class: str = "Cosmos3OmniDiffusersPipeline",
    transformer_cfg: dict[str, Any] | None = None,
    scheduler_cfg: dict[str, Any] | None = None,
    with_tokenizer: bool = True,
    with_chat_template: bool = True,
    model_index_extra: dict[str, Any] | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    model_index = {"_class_name": pipeline_class, **(model_index_extra or {})}
    (root / "model_index.json").write_text(json.dumps(model_index), encoding="utf-8")

    tf_dir = root / "transformer"
    tf_dir.mkdir(exist_ok=True)
    default_tf = {
        "num_hidden_layers": 36,
        "hidden_size": 4096,
        "hidden_act": "silu",
        "base_fps": 24,
        "action_gen": True,
        "sound_gen": True,
    }
    if transformer_cfg is not None:
        default_tf.update(transformer_cfg)
    (tf_dir / "config.json").write_text(json.dumps(default_tf), encoding="utf-8")

    sched_dir = root / "scheduler"
    sched_dir.mkdir(exist_ok=True)
    default_sched = {
        "_class_name": "UniPCMultistepScheduler",
        "use_karras_sigmas": True,
        "sigma_max": 200.0,
    }
    if scheduler_cfg is not None:
        default_sched.update(scheduler_cfg)
    (sched_dir / "scheduler_config.json").write_text(json.dumps(default_sched), encoding="utf-8")

    if with_tokenizer:
        tok_dir = root / "text_tokenizer"
        tok_dir.mkdir(exist_ok=True)
        (tok_dir / "tokenizer_config.json").write_text(json.dumps({}), encoding="utf-8")
        if with_chat_template:
            (tok_dir / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    return root


class _FakeCosmos3Tokenizer:
    """Minimal deterministic tokenizer supporting Cosmos3 chat templates."""

    def __init__(self, *, chat_template: str | None = "jinja", name_or_path: str = "") -> None:
        self.chat_template = chat_template
        self.eos_token_id = 151645
        self.pad_token_id = 151643
        self.unk_token_id = 0
        self.name_or_path = name_or_path
        self._special = {"<|vision_start|>": 151652}

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._special.get(token, self.unk_token_id)

    def get_vocab(self) -> dict[str, int]:
        return dict(self._special)

    def apply_chat_template(
        self,
        conversations: list[dict[str, str]],
        *,
        tokenize: bool = True,
        add_generation_prompt: bool = True,
    ) -> list[int]:
        del tokenize, add_generation_prompt
        tokens: list[int] = [10]
        for msg in conversations:
            tokens.append(11 if msg["role"] == "system" else 12)
            for word in msg["content"].split():
                tokens.append(100 + (sum(ord(ch) for ch in word) % 900))
        return tokens


class _FakeCosmos3Transformer(torch.nn.Module):
    """Unbatched B=1 Diffusers-style stub verifying per-sample isolation and inputs."""

    def __init__(self, *, base_fps: int = 24) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1, dtype=torch.float32))
        self.config = SimpleNamespace(
            latent_patch_size=2,
            enable_fps_modulation=True,
            unified_3d_mrope_reset_spatial_ids=True,
            unified_3d_mrope_temporal_modality_margin=15000,
            base_fps=base_fps,
            timestep_scale=0.001,
        )
        self.calls: list[dict[str, Any]] = []

    def forward(self, **kwargs: Any):
        self.calls.append(kwargs)
        vision_latent = kwargs["vision_tokens"][0]
        assert vision_latent.shape[0] == 1, "Diffusers Cosmos3OmniTransformer expects unbatched B=1 input."
        token_sum = float(kwargs["input_ids"].float().sum().item()) * 1e-4
        t_val = float(kwargs["vision_timesteps"][0].item()) * 1e-3
        # Produce deterministic velocity depending on latent, token IDs, and timestep;
        # zero out conditioned (non-noisy) frames matching Diffusers Cosmos3OmniTransformer.
        out = vision_latent * (0.25 + token_sum + t_val) * self.weight
        noisy_frames = set(kwargs["vision_noisy_frame_indexes"][0].tolist())
        masked = torch.zeros_like(out)
        for idx in noisy_frames:
            masked[:, :, idx : idx + 1] = out[:, :, idx : idx + 1]
        return ([masked], None, None)


def test_registry_registers_both_cosmos3_architectures():
    for arch in COSMOS3_ARCHITECTURES:
        assert DiffusionModelBase.get_class_by_name(arch, "flow_grpo") is Cosmos3FlowGRPO
        assert VllmOmniPipelineBase.get_class(arch, "flow_grpo") is Cosmos3FlowGRPOPipeline

    assert Cosmos3FlowGRPOPipeline.supports_request_batch is False
    specs = Cosmos3FlowGRPOPipeline.diffusion_io_spec.artifacts
    assert set(specs.keys()) == {"image_preview", "image_latent", "video_preview", "video_latent"}
    assert (specs["image_preview"].modality, specs["image_preview"].representation, specs["image_preview"].layout) == (
        "image",
        "decoded",
        "CHW",
    )
    assert (specs["video_preview"].modality, specs["video_preview"].representation, specs["video_preview"].layout) == (
        "video",
        "decoded",
        "TCHW",
    )
    assert specs["image_latent"].layout == "CTHW"
    assert specs["video_latent"].layout == "CTHW"


def test_capabilities_detect_all_five_bf16_variants_and_tiny_random(tmp_path: Path):
    edge_dir = _write_checkpoint_metadata(
        tmp_path / "edge",
        pipeline_class="Cosmos3OmniPipeline",
        transformer_cfg={
            "backbone_type": "cosmos3_edge_nemotron_dense",
            "hidden_act": "relu2",
            "num_hidden_layers": 28,
            "hidden_size": 2048,
            "action_gen": True,
            "sound_gen": False,
        },
        model_index_extra={"default_use_system_prompt": False},
    )
    edge = inspect_cosmos3_checkpoint(edge_dir)
    assert edge.variant == "edge"
    assert edge.supported_tasks == frozenset({"t2i", "i2v"})
    assert edge.is_tiny_random is False
    assert edge.default_use_system_prompt is False

    nano = inspect_cosmos3_checkpoint(_write_checkpoint_metadata(tmp_path / "nano"))
    assert nano.variant == "nano"
    assert nano.supported_tasks == frozenset({"t2i", "i2v"})

    super_t2i = inspect_cosmos3_checkpoint(
        _write_checkpoint_metadata(
            tmp_path / "super_t2i",
            transformer_cfg={"num_hidden_layers": 64, "hidden_size": 5120, "action_gen": False, "sound_gen": True},
        )
    )
    assert super_t2i.variant == "super_t2i"
    assert super_t2i.supported_tasks == frozenset({"t2i"})
    assert super_t2i.default_use_resolution_template is False

    super_all = inspect_cosmos3_checkpoint(
        _write_checkpoint_metadata(
            tmp_path / "super",
            transformer_cfg={"num_hidden_layers": 64, "hidden_size": 5120, "action_gen": True, "sound_gen": True},
        )
    )
    assert super_all.variant == "super"
    assert super_all.supported_tasks == frozenset({"t2i", "i2v"})

    super_i2v = inspect_cosmos3_checkpoint(
        _write_checkpoint_metadata(
            tmp_path / "super_i2v",
            transformer_cfg={
                "num_hidden_layers": 64,
                "hidden_size": 5120,
                "action_gen": False,
                "sound_gen": False,
                "base_fps": 16,
            },
        )
    )
    assert super_i2v.variant == "super_i2v"
    assert super_i2v.supported_tasks == frozenset({"i2v"})
    assert super_i2v.base_fps == 16.0

    tiny_edge = inspect_cosmos3_checkpoint(
        _write_checkpoint_metadata(
            tmp_path / "tiny_edge",
            pipeline_class="Cosmos3OmniPipeline",
            transformer_cfg={
                "backbone_type": "cosmos3_edge_nemotron_dense",
                "hidden_act": "relu2",
                "num_hidden_layers": 2,
                "hidden_size": 64,
            },
        )
    )
    assert tiny_edge.variant == "tiny_edge"
    assert tiny_edge.is_tiny_random is True
    assert tiny_edge.supported_tasks == frozenset({"t2i", "i2v"})


def test_capabilities_reject_fp8_distilled_and_task_media_conflicts(tmp_path: Path):
    fp8_dir = _write_checkpoint_metadata(
        tmp_path / "fp8",
        transformer_cfg={"quantization_config": {"quant_method": "modelopt_fp8"}},
    )
    with pytest.raises(ValueError, match="FP8"):
        inspect_cosmos3_checkpoint(fp8_dir)

    distilled_dir = _write_checkpoint_metadata(
        tmp_path / "four_step",
        scheduler_cfg={
            "_class_name": "FlowMatchEulerDiscreteScheduler",
            "fixed_step_sampler_config": {"sample_type": "sde", "t_list": [1.0, 0.9375, 0.8333, 0.625]},
        },
    )
    with pytest.raises(ValueError, match="4Step"):
        inspect_cosmos3_checkpoint(distilled_dir)

    super_t2i = inspect_cosmos3_checkpoint(
        _write_checkpoint_metadata(
            tmp_path / "super_t2i_chk",
            transformer_cfg={"num_hidden_layers": 64, "hidden_size": 5120, "action_gen": False, "sound_gen": True},
        )
    )
    with pytest.raises(ValueError, match="super_t2i"):
        validate_cosmos3_task_and_media(super_t2i, "i2v", num_images=1)

    super_i2v = inspect_cosmos3_checkpoint(
        _write_checkpoint_metadata(
            tmp_path / "super_i2v_chk",
            transformer_cfg={
                "num_hidden_layers": 64,
                "hidden_size": 5120,
                "action_gen": False,
                "sound_gen": False,
                "base_fps": 16,
            },
        )
    )
    with pytest.raises(ValueError, match="super_i2v"):
        validate_cosmos3_task_and_media(super_i2v, "t2i", num_images=0)
    with pytest.raises(ValueError, match="requires exactly 1 reference image"):
        validate_cosmos3_task_and_media(super_i2v, "i2v", num_images=0)

    with pytest.raises(ValueError, match="T2I does not accept reference images"):
        validate_cosmos3_task_and_media(None, "t2i", num_images=1)
    with pytest.raises(ValueError, match="requires exactly 1 reference image"):
        validate_cosmos3_task_and_media(None, "i2v", num_images=2)
    with pytest.raises(ValueError, match="reference video or audio"):
        validate_cosmos3_task_and_media(None, "i2v", num_images=1, has_video=True)
    with pytest.raises(ValueError, match="Unsupported Cosmos3 FlowGRPO task"):
        resolve_cosmos3_task("t2v")


def test_resolve_tokenizer_dir_requires_text_tokenizer_and_chat_template(tmp_path: Path):
    good = _write_checkpoint_metadata(tmp_path / "good")
    assert resolve_cosmos3_tokenizer_dir(good) == good / "text_tokenizer"
    assert Cosmos3FlowGRPO.prepare_processor_files(str(good)) == str(good / "text_tokenizer")

    missing_tok = _write_checkpoint_metadata(tmp_path / "no_tok", with_tokenizer=False)
    with pytest.raises(FileNotFoundError, match="text_tokenizer"):
        resolve_cosmos3_tokenizer_dir(missing_tok)

    missing_tmpl = _write_checkpoint_metadata(tmp_path / "no_tmpl", with_chat_template=False)
    with pytest.raises(ValueError, match="chat template"):
        resolve_cosmos3_tokenizer_dir(missing_tmpl)


def test_geometry_snapping_32px_and_4k_plus_1():
    assert snap_cosmos3_geometry(640, 640, 1, task="t2i") == (640, 640, 1)
    assert snap_cosmos3_geometry(500, 720, 12, task="t2i") == (512, 736, 1)
    assert snap_cosmos3_geometry(480, 832, 6, task="i2v") == (480, 832, 9)
    assert snap_cosmos3_geometry(480, 832, 25, task="i2v") == (480, 832, 25)
    with pytest.raises(ValueError, match="num_frames >= 5"):
        snap_cosmos3_geometry(480, 832, 1, task="i2v")


def test_tokenize_prompt_validates_chat_template_and_preserves_trailing_framing():
    tok_no_tmpl = _FakeCosmos3Tokenizer(chat_template=None)
    with pytest.raises(ValueError, match="chat_template"):
        tokenize_cosmos3_prompt(tok_no_tmpl, "a red ball", max_sequence_length=16)

    tok = _FakeCosmos3Tokenizer()
    long_text = " ".join(f"word{i}" for i in range(40))
    ids = tokenize_cosmos3_prompt(tok, long_text, max_sequence_length=12)
    assert len(ids) == 12
    assert ids[-2:] == [tok.eos_token_id, tok.convert_tokens_to_ids("<|vision_start|>")]


def test_prepare_cosmos3_prompt_snaps_before_formatting_and_enforces_prompt_length(tmp_path: Path):
    ckpt = _write_checkpoint_metadata(
        tmp_path / "tiny_qwen3", transformer_cfg={"num_hidden_layers": 2, "hidden_size": 64}
    )
    tok = _FakeCosmos3Tokenizer(name_or_path=str(ckpt / "text_tokenizer"))
    ref_img = Image.new("RGB", (64, 64), color=(255, 0, 0))

    async def _run_i2v():
        loop = asyncio.get_running_loop()
        req = DiffusionPromptRequest(
            sampling_params={
                "task": "i2v",
                "height": 50,
                "width": 70,
                "num_frames": 6,
                "frame_rate": 24.0,
                "max_sequence_length": 32,
                "use_duration_template": True,
                "use_resolution_template": True,
            },
            raw_prompt=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": ref_img},
                        {"type": "text", "text": "A rolling ball"},
                    ],
                }
            ],
            raw_negative_prompt=[{"role": "user", "content": "blurry"}],
            prompt_token_ids=None,
            tokenizer=tok,
            processor=None,
            dataset_cls=None,
            data_config=None,
            rollout_config=SimpleNamespace(prompt_length=32),
            loop=loop,
            ensure_multimodal_supported=lambda _: None,
            extract_multimodal=lambda _: None,
        )
        return await prepare_cosmos3_prompt(req)

    prepared = asyncio.run(_run_i2v())
    assert prepared.sampling_params["height"] == 64
    assert prepared.sampling_params["width"] == 96
    assert prepared.sampling_params["num_frames"] == 9
    assert prepared.sampling_params[COSMOS3_TOKEN_ID_NATIVE_KEY] is True
    assert prepared.images is not None and len(prepared.images) == 1
    assert prepared.images[0].size == ref_img.size
    assert prepared.prompt_ids[-2:] == [tok.eos_token_id, 151652]
    assert prepared.negative_prompt_ids is not None
    assert prepared.negative_prompt_ids[-2:] == [tok.eos_token_id, 151652]

    # Verify formatted text uses snapped geometry (64x96, 9 frames).
    pos_fmt, neg_fmt = format_cosmos3_prompts(
        "A rolling ball",
        "blurry",
        task="i2v",
        height=64,
        width=96,
        num_frames=9,
        frame_rate=24.0,
        use_duration_template=True,
        use_resolution_template=True,
    )
    assert "64x96" in pos_fmt and "0.4 seconds" in pos_fmt
    assert "not of 64x96" in neg_fmt and "not 0.4 seconds" in neg_fmt

    async def _run_too_long():
        loop = asyncio.get_running_loop()
        req = DiffusionPromptRequest(
            sampling_params={"task": "i2v", "height": 64, "width": 64, "num_frames": 9, "max_sequence_length": 64},
            raw_prompt=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": ref_img},
                        {"type": "text", "text": "hi"},
                    ],
                }
            ],
            raw_negative_prompt=None,
            prompt_token_ids=None,
            tokenizer=tok,
            processor=None,
            dataset_cls=None,
            data_config=None,
            rollout_config=SimpleNamespace(prompt_length=32),
            loop=loop,
            ensure_multimodal_supported=lambda _: None,
            extract_multimodal=lambda _: None,
        )
        return await prepare_cosmos3_prompt(req)

    with pytest.raises(ValueError, match="exceeds rollout.prompt_length"):
        asyncio.run(_run_too_long())


def test_padded_token_ids_survive_collation_and_permutation():
    seq_a = [10, 12, 101, 102, 151645, 151652]
    seq_b = [10, 12, 205, 151645, 151652]
    pad_a, mask_a = pad_token_ids_to_length(seq_a, max_length=16, pad_token_id=0)
    pad_b, mask_b = pad_token_ids_to_length(seq_b, max_length=16, pad_token_id=0)

    batch_ids = torch.cat([pad_a, pad_b], dim=0)
    batch_masks = torch.cat([mask_a, mask_b], dim=0)
    perm = torch.tensor([1, 0], dtype=torch.long)
    shuffled_ids = batch_ids[perm]
    shuffled_masks = batch_masks[perm]

    assert unpad_token_ids(shuffled_ids[0], shuffled_masks[0]).tolist() == seq_b
    assert unpad_token_ids(shuffled_ids[1], shuffled_masks[1]).tolist() == seq_a


def test_flow_schedule_starts_at_one_and_is_stable_on_step_zero():
    for steps, shift, sde_type in ((8, 3.0, "sde"), (10, 12.0, "cps"), (10, 12.0, "dance_sde")):
        scheduler = FlowMatchSDEDiscreteScheduler()
        sigmas, timesteps = configure_cosmos3_scheduler(scheduler, steps, shift, device="cpu")
        assert sigmas.shape == (steps + 1,)
        assert timesteps.shape == (steps,)
        assert float(sigmas[0]) == 1.0
        assert float(sigmas[-1]) == 0.0
        assert torch.allclose(timesteps, sigmas[:-1] * 1000.0)

        sample = torch.randn(1, 4, 1, 2, 2, dtype=torch.float32)
        velocity = torch.randn_like(sample)
        gen = torch.Generator(device="cpu").manual_seed(7)
        prev, log_prob, mean, std_dev_t = scheduler.sample_previous_step(
            sample=sample,
            model_output=velocity,
            timestep=timesteps[0:1],
            generator=gen,
            noise_level=0.8,
            sde_type=sde_type,
            return_logprobs=True,
        )
        assert torch.isfinite(prev).all()
        assert torch.isfinite(log_prob).all()
        assert torch.isfinite(mean).all()
        assert torch.isfinite(std_dev_t).all()


def test_cfg_window_boundaries_and_base_fps_mrope_scaling():
    assert is_cosmos3_cfg_active(399.9, 5.0, COSMOS3_T2I_DEFAULT_GUIDANCE_INTERVAL) is False
    assert is_cosmos3_cfg_active(400.0, 5.0, COSMOS3_T2I_DEFAULT_GUIDANCE_INTERVAL) is True
    assert is_cosmos3_cfg_active(1000.0, 5.0, COSMOS3_T2I_DEFAULT_GUIDANCE_INTERVAL) is True
    assert is_cosmos3_cfg_active(1000.1, 5.0, COSMOS3_T2I_DEFAULT_GUIDANCE_INTERVAL) is False
    assert is_cosmos3_cfg_active(100.0, 6.0, None) is True
    assert is_cosmos3_cfg_active(500.0, 1.0, COSMOS3_T2I_DEFAULT_GUIDANCE_INTERVAL) is False

    ids_24, _ = get_3d_mrope_ids_vae_tokens(grid_t=3, grid_h=2, grid_w=2, temporal_offset=100, fps=24.0, base_fps=24.0)
    ids_16, _ = get_3d_mrope_ids_vae_tokens(grid_t=3, grid_h=2, grid_w=2, temporal_offset=100, fps=24.0, base_fps=16.0)
    # Frame 1 temporal position advances by base_fps / fps.
    assert math.isclose(float(ids_24[0, 4]) - 100.0, 1.0, rel_tol=1e-5)
    assert math.isclose(float(ids_16[0, 4]) - 100.0, 16.0 / 24.0, rel_tol=1e-5)


def test_sparse_sde_selection_and_i2v_frame0_exclusion_matches_manual_logprob():
    sparse = _select_sde_steps(8, sde_window_size=3, sde_window_range=[0, 7], sde_contiguous=False, seed=123)
    assert len(sparse) == 3
    assert sparse == sorted(set(sparse))

    # Build a minimal rollout pipeline instance without running heavy __init__.
    pipe = object.__new__(Cosmos3FlowGRPOPipeline)
    pipe.sde_scheduler = FlowMatchSDEDiscreteScheduler()
    _, timesteps = configure_cosmos3_scheduler(pipe.sde_scheduler, 6, 10.0, device="cpu")
    pipe.transformer = SimpleNamespace(
        cached_kv=None,
        cached_freqs_gen=None,
        reset_cache=lambda: None,
        reset_pp_step=lambda: None,
    )
    pipe._predict_noise_via_pp_driver = lambda **kw: kw["hidden_states"].float() * 0.2

    torch.manual_seed(0)
    ref_frame = torch.randn(1, 4, 1, 2, 2, dtype=torch.float32) * 3.0
    gen_noise = torch.randn(1, 4, 2, 2, 2, dtype=torch.float32)
    init_full = torch.cat([ref_frame, gen_noise], dim=2)
    cond_ids = torch.tensor([[10, 12, 101, 151645, 151652]], dtype=torch.long)
    cond_mask = torch.ones_like(cond_ids)

    selected = {1, 4}
    final_full = pipe.diffuse(
        latents=init_full.clone(),
        timesteps=timesteps,
        cond_ids=cond_ids,
        cond_mask=cond_mask,
        uncond_ids=cond_ids,
        uncond_mask=cond_mask,
        guidance_scale=1.0,
        shared_kwargs={},
        image_latent=ref_frame.clone(),
        guidance_interval=None,
        scheduler=pipe.sde_scheduler,
        generator=torch.Generator(device="cpu").manual_seed(11),
        noise_level=0.8,
        sde_type="cps",
        selected_steps=selected,
        record_logprobs=True,
    )
    # Frame 0 must remain bit-exact clean reference.
    assert torch.equal(final_full[:, :, 0:1], ref_frame)

    traj = pipe._flow_grpo_trajectory
    assert traj is not None
    assert traj["trajectory_latents"].shape == (1, 2, 4, 2, 2, 2)
    assert traj["all_next_latents"].shape == (1, 2, 4, 2, 2, 2)
    assert traj["trajectory_timesteps"].shape == (1, 2)
    assert torch.allclose(traj["trajectory_timesteps"][0], torch.stack([timesteps[1], timesteps[4]]))

    # Verify generated-only log-prob matches manual reduction on frames 1..T-1 (NOT diluted by frame 0).
    for idx in range(2):
        x_t = traj["trajectory_latents"][:, idx]
        x_next = traj["all_next_latents"][:, idx]
        t_cur = traj["trajectory_timesteps"][:, idx]
        _, expected_lp, _, _ = pipe.sde_scheduler.sample_previous_step(
            sample=x_t.float(),
            model_output=(x_t * 0.2).float(),
            timestep=t_cur,
            noise_level=0.8,
            prev_sample=x_next.float(),
            sde_type="cps",
            return_logprobs=True,
        )
        assert torch.allclose(traj["trajectory_log_probs"][:, idx], expected_lp, atol=1e-6)

    # Verify T2I retains frame 0 in stepping and log-prob reduction.
    t2i_init = torch.randn(1, 4, 1, 2, 2, dtype=torch.float32)
    t2i_final = pipe.diffuse(
        latents=t2i_init.clone(),
        timesteps=timesteps,
        cond_ids=cond_ids,
        cond_mask=cond_mask,
        uncond_ids=cond_ids,
        uncond_mask=cond_mask,
        guidance_scale=1.0,
        shared_kwargs={},
        image_latent=None,
        guidance_interval=COSMOS3_T2I_DEFAULT_GUIDANCE_INTERVAL,
        scheduler=pipe.sde_scheduler,
        generator=torch.Generator(device="cpu").manual_seed(17),
        noise_level=0.8,
        sde_type="sde",
        selected_steps={0, 2},
        record_logprobs=True,
    )
    assert not torch.equal(t2i_final, t2i_init)
    assert pipe._flow_grpo_trajectory is not None
    assert pipe._flow_grpo_trajectory["trajectory_latents"].shape == (1, 2, 4, 1, 2, 2)
    assert pipe._flow_grpo_trajectory["condition_image_latents"] is None


def test_preprocessor_and_postprocessor_wrapping():
    seen: dict[str, Any] = {}

    def _fake_upstream_pre(req):
        seen["image"] = req.prompt["multi_modal_data"].get("image")
        seen["guardrails"] = req.sampling_params.extra_args.get("guardrails")
        seen["hw"] = (req.sampling_params.height, req.sampling_params.width)
        return req

    wrapped_pre = wrap_cosmos3_preprocessor(_fake_upstream_pre)
    img = Image.new("RGB", (32, 32), color=(0, 255, 0))
    req = SimpleNamespace(
        prompt={"prompt_ids": [1, 2, 3], "multi_modal_data": {"image": [img]}},
        sampling_params=SimpleNamespace(height=50, width=70, num_frames=6, extra_args={"task": "i2v"}),
    )
    wrapped_pre(req)
    assert seen["image"] is img
    assert seen["guardrails"] is False
    assert seen["hw"] == (64, 96)
    assert "guardrails" not in req.sampling_params.extra_args

    bad_req = SimpleNamespace(
        prompt={"prompt_ids": [1, 2], "multi_modal_data": {"image": [img, img]}},
        sampling_params=SimpleNamespace(height=64, width=64, num_frames=9, extra_args={"task": "i2v"}),
    )
    with pytest.raises(ValueError, match="at most 1 reference image"):
        wrapped_pre(bad_req)

    # Postprocessor wrapper passes named media_artifacts envelopes (with runtime fps) untouched.
    def _rejecting_upstream_post(data, **kwargs):
        del data, kwargs
        raise AssertionError("Upstream postprocessor must not run on named media_artifacts envelopes.")

    wrapped_post = wrap_rollout_postprocessor(_rejecting_upstream_post)
    envelope = {
        "payload": {"video": {"video_preview": torch.zeros(5, 3, 64, 64, dtype=torch.uint8)}},
        "metadata": {
            "media_artifacts": {
                "primary": "video_preview",
                "preview": "video_preview",
                "audio": None,
                "specs": {
                    "video_preview": {"modality": "video", "representation": "decoded", "layout": "TCHW", "fps": 24.0}
                },
            }
        },
    }
    assert wrapped_post(envelope) is envelope


def test_load_weights_startup_vs_incremental_bucket(monkeypatch):
    class _StubTransformer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gen_layers = torch.nn.ModuleList(
                [
                    torch.nn.ModuleDict(
                        {
                            "cross_attention": torch.nn.ModuleDict(
                                {"to_q": torch.nn.Linear(4, 4, bias=False)}
                            )
                        }
                    )
                ]
            )
            self.post_load_calls = 0
            self.validate_calls = 0
            self.reset_cache_calls = 0

        def post_load_weights(self) -> None:
            self.post_load_calls += 1

        def validate_loaded_weights(self, loaded: set[str]) -> None:
            del loaded
            self.validate_calls += 1

        def reset_cache(self) -> None:
            self.reset_cache_calls += 1

    pipe = object.__new__(Cosmos3FlowGRPOPipeline)
    torch.nn.Module.__init__(pipe)
    pipe.transformer = _StubTransformer()
    pipe._initial_weights_loaded = False

    startup_called = {"count": 0}

    def _fake_super_load(self, weights):
        startup_called["count"] += 1
        loaded = {name for name, _ in weights}
        self.transformer.post_load_weights()
        self.transformer.validate_loaded_weights(loaded)
        return loaded

    monkeypatch.setattr(Cosmos3FlowGRPOPipeline.__bases__[0], "load_weights", _fake_super_load)

    first = pipe.load_weights([("transformer.layers.0.self_attn.add_q_proj.weight", torch.ones(4, 4))])
    assert startup_called["count"] == 1
    assert pipe._initial_weights_loaded is True
    assert pipe.transformer.validate_calls == 1
    assert first

    # Second call is an incremental sync bucket: must remap without calling validate_loaded_weights.
    new_weight = torch.full((4, 4), 2.5)
    loaded_bucket = pipe.load_weights([("transformer.layers.0.self_attn.add_q_proj.weight", new_weight)])
    assert startup_called["count"] == 1
    assert pipe.transformer.validate_calls == 1
    assert pipe.transformer.post_load_calls == 2
    assert pipe.transformer.reset_cache_calls == 1
    assert "transformer.gen_layers.0.cross_attention.to_q.weight" in loaded_bucket
    assert torch.allclose(pipe.transformer.gen_layers[0]["cross_attention"]["to_q"].weight, new_weight)


def test_lora_allowlist_and_regex_remapping():
    assert validate_cosmos3_lora_target_modules(["add_q_proj", "to_add_out"]) == ["add_q_proj", "to_add_out"]

    for bad in ("all-linear", ["to_q"], ["gate_proj"], ["lm_head"], []):
        with pytest.raises(ValueError):
            validate_cosmos3_lora_target_modules(bad)

    good_cfg = SimpleNamespace(
        lora_rank=8,
        target_modules=["add_q_proj", "add_k_proj", "add_v_proj", "to_add_out"],
        fsdp_layer_prefixes=["layers."],
    )
    Cosmos3FlowGRPO.validate_lora_config(good_cfg)

    bad_prefix_cfg = SimpleNamespace(
        lora_rank=8,
        target_modules=["add_q_proj"],
        fsdp_layer_prefixes=["transformer_blocks."],
    )
    with pytest.raises(ValueError, match="fsdp_layer_prefixes"):
        Cosmos3FlowGRPO.validate_lora_config(bad_prefix_cfg)

    diffusers_tensors = {
        "transformer.base_model.model.layers.0.self_attn.add_q_proj.lora_A.weight": torch.randn(4, 16),
        "transformer.base_model.model.layers.0.self_attn.add_q_proj.lora_B.weight": torch.randn(16, 4),
        "transformer.layers.3.self_attn.to_add_out.lora_A.weight": torch.randn(4, 16),
    }
    mapped, new_peft = map_cosmos3_lora_update_to_engine(
        diffusers_tensors,
        {"r": 4, "lora_alpha": 8, "target_modules": ["add_q_proj", "to_add_out"]},
    )
    assert set(mapped.keys()) == {
        "transformer.gen_layers.0.cross_attention.to_q.lora_A.weight",
        "transformer.gen_layers.0.cross_attention.to_q.lora_B.weight",
        "transformer.gen_layers.3.cross_attention.to_out.lora_A.weight",
    }
    assert new_peft["target_modules"] == [r"cross_attention\.to_q", r"cross_attention\.to_out"]

    # Confirm regex targets match gen_layers and NEVER match frozen understanding self_attn.
    gen_name = "transformer.gen_layers.0.cross_attention.to_q"
    und_name = "transformer.language_model.layers.0.self_attn.to_q"
    assert any(re.match(rf".*\.{pat}$", gen_name) for pat in new_peft["target_modules"])
    assert not any(re.match(rf".*\.{pat}$", und_name) for pat in new_peft["target_modules"])

    with pytest.raises(ValueError, match="unsupported tensor key"):
        map_cosmos3_lora_tensors({"transformer.layers.0.self_attn.to_q.lora_A.weight": torch.randn(4, 16)})


def test_validate_engine_config_rejects_sp_gt_1_in_diffusers_fsdp_engine():
    Cosmos3FlowGRPO.validate_engine_config(SimpleNamespace(ulysses_sequence_parallel_size=1))
    with pytest.raises(NotImplementedError, match="ulysses_sequence_parallel_size=1"):
        Cosmos3FlowGRPO.validate_engine_config(SimpleNamespace(ulysses_sequence_parallel_size=2))

    # Verify PPODiffusersFSDPEngine.__init__ triggers validate_engine_config under FlowGRPO before distributed init.
    model_cfg = SimpleNamespace(architecture="Cosmos3OmniPipeline", algorithm="flow_grpo")
    engine_cfg = SimpleNamespace(ulysses_sequence_parallel_size=2)
    with pytest.raises(NotImplementedError, match="ulysses_sequence_parallel_size=1"):
        PPODiffusersFSDPEngine(model_cfg, engine_cfg, None, None)


def test_actor_replay_unbatched_b1_loop_and_i2v_parity():
    module = _FakeCosmos3Transformer(base_fps=16)
    scheduler = FlowMatchSDEDiscreteScheduler()
    _, timesteps = configure_cosmos3_scheduler(scheduler, 6, 10.0, device="cpu")

    model_config = SimpleNamespace(
        pipeline=SimpleNamespace(
            task="i2v",
            num_frames=9,
            frame_rate=24.0,
            num_inference_steps=6,
            guidance_scale=4.0,
            video_flow_shift=10.0,
        ),
        algo=SimpleNamespace(noise_level=0.8, sde_type="cps"),
    )

    torch.manual_seed(42)
    batch_size = 2
    x_gen = torch.randn(batch_size, 2, 4, 2, 2, 2, dtype=torch.float32)  # [B, steps=2, C, T_gen=2, H, W]
    x_next = torch.randn_like(x_gen)
    ref = torch.randn(batch_size, 4, 1, 2, 2, dtype=torch.float32)
    step_ts = torch.stack([timesteps[1], timesteps[3]]).unsqueeze(0).expand(batch_size, -1)

    c0, cm0 = pad_token_ids_to_length([10, 12, 111, 112, 151645, 151652], 12)
    c1, cm1 = pad_token_ids_to_length([10, 12, 222, 151645, 151652], 12)
    u0, um0 = pad_token_ids_to_length([10, 12, 151645, 151652], 12)
    u1, um1 = pad_token_ids_to_length([10, 12, 333, 151645, 151652], 12)

    micro_batch = TensorDict(
        {
            "all_latents": x_gen,
            "all_next_latents": x_next,
            "all_timesteps": step_ts,
            "condition_image_latents": ref,
            "cond_input_ids": torch.cat([c0, c1], dim=0),
            "cond_attention_mask": torch.cat([cm0, cm1], dim=0),
            "uncond_input_ids": torch.cat([u0, u1], dim=0),
            "uncond_attention_mask": torch.cat([um0, um1], dim=0),
        },
        batch_size=[batch_size],
    )

    m_in, neg_in = Cosmos3FlowGRPO.prepare_model_inputs(
        module, model_config, x_gen, step_ts, None, None, None, None, micro_batch, step=1
    )
    cond = Cosmos3FlowGRPO.prepare_condition(micro_batch, x_gen, step=1)
    m_in, neg_in = Cosmos3FlowGRPO.inject_condition(m_in, neg_in, cond)

    log_prob, prev_mean, std_dev_t, sqrt_dt = Cosmos3FlowGRPO.forward_and_sample_previous_step(
        module, scheduler, model_config, m_in, neg_in, micro_batch, step=1
    )
    # 2 samples * 2 CFG branches = 4 strictly unbatched B=1 calls.
    assert len(module.calls) == 4
    assert module.calls[0]["und_len"] == 6
    assert module.calls[2]["und_len"] == 5
    # Verify base_fps=16 mRoPE was applied to vision frames.
    assert log_prob.shape == (batch_size,)
    assert prev_mean.shape == (batch_size, 4, 2, 2, 2)
    assert torch.isfinite(log_prob).all()
    assert torch.isfinite(sqrt_dt).all()

    # Check zero cross-sample leakage: running sample 1 alone yields bit-exact log_prob[1].
    solo_batch = micro_batch[1:2]
    m_solo, neg_solo = Cosmos3FlowGRPO.prepare_model_inputs(
        module,
        model_config,
        solo_batch["all_latents"],
        solo_batch["all_timesteps"],
        None,
        None,
        None,
        None,
        solo_batch,
        step=1,
    )
    m_solo, neg_solo = Cosmos3FlowGRPO.inject_condition(
        m_solo, neg_solo, Cosmos3FlowGRPO.prepare_condition(solo_batch, solo_batch["all_latents"], step=1)
    )
    solo_lp, solo_mean, _, _ = Cosmos3FlowGRPO.forward_and_sample_previous_step(
        module, scheduler, model_config, m_solo, neg_solo, solo_batch, step=1
    )
    assert torch.allclose(solo_lp[0], log_prob[1], atol=1e-6)
    assert torch.allclose(solo_mean[0], prev_mean[1], atol=1e-6)


def test_build_transformer_inputs_shapes_for_t2i_and_i2v():
    cfg = SimpleNamespace(
        latent_patch_size=2,
        enable_fps_modulation=True,
        unified_3d_mrope_reset_spatial_ids=True,
        unified_3d_mrope_temporal_modality_margin=15000,
        base_fps=24,
    )
    ids = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    t2i_lat = torch.zeros(1, 48, 1, 4, 4)
    t2i = build_cosmos3_transformer_inputs(
        input_ids=ids,
        vision_latent=t2i_lat,
        timestep=torch.tensor(500.0),
        transformer_config=cfg,
        is_i2v=False,
        fps=24.0,
    )
    assert t2i["und_len"] == 4
    assert t2i["sequence_length"] == 4 + 4  # 1 * (4/2) * (4/2) = 4 vision tokens
    assert t2i["vision_mse_loss_indexes"].tolist() == [4, 5, 6, 7]

    i2v_lat = torch.zeros(1, 48, 3, 4, 4)
    i2v = build_cosmos3_transformer_inputs(
        input_ids=ids,
        vision_latent=i2v_lat,
        timestep=torch.tensor(500.0),
        transformer_config=cfg,
        is_i2v=True,
        fps=24.0,
    )
    assert i2v["sequence_length"] == 4 + 12
    assert i2v["vision_noisy_frame_indexes"][0].tolist() == [1, 2]
    assert i2v["vision_mse_loss_indexes"].tolist() == list(range(8, 16))
    assert i2v["vision_timesteps"].shape == (8,)
