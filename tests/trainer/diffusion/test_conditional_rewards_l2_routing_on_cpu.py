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
"""CPU tests for prompt-level conditional rewards, fps='auto', and L2 routing normalization."""

import math
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from transfer_queue import KVBatchMeta
from verl import DataProto

from verl_omni.protocol.rollout_media import ArtifactContractError, MediaArtifact, MediaSpec, artifact_fields
from verl_omni.reward_loop.reward_loop import OmniRewardLoopManager
from verl_omni.reward_loop.reward_manager.multi import MultiVisualRewardManager
from verl_omni.trainer.config.algorithm import DiffusionAlgoConfig
from verl_omni.trainer.diffusion import diffusion_algos
from verl_omni.trainer.diffusion.diffusion_metric_utils import (
    compute_data_metrics_diffusion,
    compute_reward_extra_metrics_diffusion,
)
from verl_omni.trainer.diffusion.v1 import tq_utils
from verl_omni.utils.reward_score import desync, videoalign
from verl_omni.utils.reward_score.reward_utils import resolve_video_reward_tensor
from verl_omni.workers.config.reward import named_streaming_enabled

THIS_MODULE = "tests/trainer/diffusion/test_conditional_rewards_l2_routing_on_cpu.py"


def reward_always_applicable(data_source, solution_image, ground_truth, extra_info):
    del data_source, solution_image, ground_truth, extra_info
    return {"score": 0.6, "applicable": True}


def reward_inapplicable(data_source, solution_image, ground_truth, extra_info):
    del data_source, solution_image, ground_truth, extra_info
    return {"score": 99.0, "applicable": False, "reason": "no_dialogue"}


def reward_inapplicable_without_score(data_source, solution_image, ground_truth, extra_info):
    del data_source, solution_image, ground_truth, extra_info
    return {"applicable": False}


def reward_bad_applicable_type(data_source, solution_image, ground_truth, extra_info):
    del data_source, solution_image, ground_truth, extra_info
    return {"score": 0.5, "applicable": "yes"}


def _make_config(reward_functions: dict) -> OmegaConf:
    with initialize_config_dir(config_dir=os.path.abspath("verl_omni/trainer/config"), version_base=None):
        config = compose(config_name="diffusion_trainer")
    config.reward.reward_functions = OmegaConf.create(reward_functions)
    config.reward.reward_model.enable = False
    return config


def _make_single_sample() -> DataProto:
    return DataProto.from_dict(
        tensors={"responses": torch.zeros(1, 3, 8, 8, dtype=torch.uint8)},
        non_tensors={
            "data_source": ["test"],
            "reward_model": [{"ground_truth": "prompt"}],
            "media_kind": ["image"],
            "extra_info": [{}],
        },
    )


def _make_omni_nft_batch(
    *,
    scores: torch.Tensor,
    uid: list[str],
    reward_names: list[str],
    valid_mask: torch.Tensor | None = None,
    std_ema_state: dict[str, float] | None = None,
) -> DataProto:
    batch_size = scores.shape[0]
    tensors: dict[str, torch.Tensor] = {
        "video_latents_clean": torch.zeros(batch_size, 3, 2),
        "audio_latents_clean": torch.zeros(batch_size, 2, 2),
        "train_timesteps": torch.tensor([[100, 500]], dtype=torch.long).repeat(batch_size, 1),
        "rm_scores": scores,
    }
    if valid_mask is not None:
        tensors["reward_valid_mask"] = valid_mask
    meta_info: dict[str, object] = {"reward_names": reward_names}
    if std_ema_state is not None:
        meta_info["reward_std_ema"] = std_ema_state
    return DataProto.from_dict(
        tensors=tensors,
        non_tensors={"uid": np.array(uid, dtype=object)},
        meta_info=meta_info,
    )


def _make_omni_nft_config(
    routing_by_name: dict[str, dict[str, float]],
    *,
    routing_weight_norm: str = "none",
    adv_clip_max: float = 2.5,
    norm_adv_by_std: bool = True,
    global_std: bool = True,
) -> SimpleNamespace:
    return SimpleNamespace(
        algorithm=SimpleNamespace(
            norm_adv_by_std_in_grpo=norm_adv_by_std,
            global_std=global_std,
            adv_mode="continuous",
            timestep_fraction=1.0,
            routing_weight_norm=routing_weight_norm,
        ),
        actor_rollout_ref=SimpleNamespace(
            actor=SimpleNamespace(
                diffusion_loss=SimpleNamespace(adv_clip_max=adv_clip_max),
                data_loader_seed=42,
            )
        ),
        reward=SimpleNamespace(
            reward_functions={name: {"routing_weights": weights} for name, weights in routing_by_name.items()}
        ),
    )


@pytest.mark.asyncio
async def test_multi_reward_manager_skips_inapplicable_terms_without_polluting_score():
    config = _make_config(
        {
            "active": {"path": THIS_MODULE, "name": "reward_always_applicable", "weight": 0.5, "required": True},
            "speech": {"path": THIS_MODULE, "name": "reward_inapplicable", "weight": 0.3, "required": True},
            "anchor": {
                "path": THIS_MODULE,
                "name": "reward_inapplicable_without_score",
                "weight": 0.2,
                "required": True,
            },
        }
    )
    manager = MultiVisualRewardManager(config, MagicMock(), compute_score=None)
    result = await manager.run_single(_make_single_sample())

    assert result["reward_score"] == pytest.approx(0.3)
    extra = result["reward_extra_info"]
    assert extra["reward/active"] == pytest.approx(0.6)
    assert extra["reward/active/applicable"] is True
    assert "reward/speech" not in extra
    assert extra["reward/speech/applicable"] is False
    assert extra["reward/speech/reason"] == "no_dialogue"
    assert "reward/anchor" not in extra
    assert extra["reward/anchor/applicable"] is False


@pytest.mark.asyncio
async def test_multi_reward_manager_rejects_non_bool_applicable():
    config = _make_config(
        {"bad": {"path": THIS_MODULE, "name": "reward_bad_applicable_type", "weight": 1.0, "required": True}}
    )
    manager = MultiVisualRewardManager(config, MagicMock(), compute_score=None)
    with pytest.raises(RuntimeError, match="applicable.*must be bool"):
        await manager.run_single(_make_single_sample())


@pytest.mark.asyncio
@pytest.mark.parametrize("scorer", ["desync", "videoalign"])
async def test_fps_auto_resolves_preview_artifact_fps_through_manager_and_scorers(scorer: str):
    config = _make_config(
        {
            "av": {
                "path": f"pkg://verl_omni.utils.reward_score.{scorer}",
                "name": "compute_score",
                "required": True,
                "audio_layout": "CT",
                "fps": "auto",
                "model": "av_model",
            }
        }
    )
    config.reward.models = OmegaConf.create({"av_model": {"backend": "native"}})
    manager = MultiVisualRewardManager(config, MagicMock(), compute_score=None)
    logits = torch.zeros((2, 1, 21) if scorer == "desync" else (1, 3))
    if scorer == "desync":
        logits[:, :, 10] = 1.0
    model = SimpleNamespace(infer=AsyncMock(return_value=logits))
    manager.set_reward_executors(None, {"av_model": SimpleNamespace(reward_kwargs=lambda: {"reward_model": model})})

    frames = torch.zeros(4, 3, 4, 4, dtype=torch.uint8)
    video_artifact = MediaArtifact(MediaSpec("video", "decoded", "TCHW", fps=24.0), frames)
    audio_artifact = MediaArtifact(MediaSpec("audio", "decoded", "CT", sample_rate=24000), torch.ones(1, 480))
    fields = artifact_fields({"video": video_artifact, "audio": audio_artifact}, "video", "video")
    data = DataProto.from_dict(
        tensors={
            "responses": frames.unsqueeze(0),
            **{key: value.unsqueeze(0) for key, value in fields.items() if isinstance(value, torch.Tensor)},
        },
        non_tensors={
            "data_source": ["test"],
            "reward_model": [{"ground_truth": "a video"}],
            "extra_info": [{}],
            **{key: [value] for key, value in fields.items() if not isinstance(value, torch.Tensor)},
        },
    )
    result = await manager.run_single(data)
    assert model.infer.await_count == 1
    assert math.isfinite(result["reward_score"])

    resolved_tensor, resolved_fps = resolve_video_reward_tensor(
        frames,
        {"media_artifacts": {"video": video_artifact}, "preview_artifact": "video"},
        "auto",
    )
    assert resolved_fps == pytest.approx(24.0)
    assert torch.equal(resolved_tensor, frames)


@pytest.mark.asyncio
@pytest.mark.parametrize("scorer_mod", [videoalign, desync])
async def test_fps_auto_raises_artifact_contract_error_when_preview_fps_missing(scorer_mod):
    frames = torch.zeros(2, 3, 4, 4, dtype=torch.uint8)
    model = SimpleNamespace(infer=AsyncMock())
    with pytest.raises(ArtifactContractError, match="fps='auto'"):
        await scorer_mod.compute_score(
            reward_model=model,
            solution_image=frames,
            extra_info={},
            fps="auto",
            ground_truth="prompt",
        )
    model.infer.assert_not_awaited()


@pytest.mark.asyncio
async def test_reward_loop_emits_rm_scores_and_reward_valid_mask_for_conditional_components():
    data = DataProto.from_dict(tensors={"responses": torch.zeros(2, 3, 2, 2, dtype=torch.uint8)})
    manager = object.__new__(OmniRewardLoopManager)
    manager._preserve_reward_components = True
    manager._reward_dispatch_batch_sizes = {}
    manager.config = OmegaConf.create({"reward": {"reward_functions": {"anchor": {}, "quality": {}}}})
    compute = AsyncMock(
        return_value=[
            {
                "reward_score": 0.8,
                "reward_extra_info": {
                    "reward/quality": 0.8,
                    "reward/quality/applicable": True,
                    "reward/anchor/applicable": False,
                },
            },
            {
                "reward_score": 1.4,
                "reward_extra_info": {
                    "reward/quality": 0.5,
                    "reward/quality/applicable": True,
                    "reward/anchor": 0.9,
                    "reward/anchor/applicable": True,
                },
            },
        ]
    )
    manager._reward_worker_groups = {"all": [SimpleNamespace(compute_score_batch=SimpleNamespace(remote=compute))]}

    output = await manager._compute_named_model_scores(data)

    assert output.meta_info["reward_names"] == ["anchor", "quality"]
    torch.testing.assert_close(output.batch["rm_scores"], torch.tensor([[0.0, 0.8], [0.9, 0.5]]))
    torch.testing.assert_close(
        output.batch["reward_valid_mask"],
        torch.tensor([[False, True], [True, True]], dtype=torch.bool),
    )


def test_sidecar_and_metrics_persist_reward_valid_mask_and_boolean_applicable():
    sidecar = tq_utils.DiffusionStepSidecar()
    meta = KVBatchMeta(
        partition_id="train",
        keys=["p0_0_0", "p0_1_0", "p1_0_0", "p1_1_0"],
        tags=[
            {"gen_batch_seq": 0, "prompt_index": 0},
            {"gen_batch_seq": 0, "prompt_index": 0},
            {"gen_batch_seq": 0, "prompt_index": 1},
            {"gen_batch_seq": 0, "prompt_index": 1},
        ],
    )
    rm_scores = torch.tensor([[0.0, 0.4], [0.0, 0.8], [1.0, 0.2], [0.6, 0.6]])
    valid_mask = torch.tensor([[False, True], [False, True], [True, True], [True, True]], dtype=torch.bool)
    data = DataProto.from_dict(
        tensors={
            "sample_level_scores": rm_scores,
            "sample_level_rewards": rm_scores,
            "reward_valid_mask": valid_mask,
        },
        non_tensors={
            "uid": np.array(["p0", "p0", "p1", "p1"], dtype=object),
            "reward/anchor": np.array([None, None, 1.0, 0.6], dtype=object),
            "reward/anchor/applicable": np.array([False, False, True, True], dtype=bool),
            "reward/quality": np.array([0.4, 0.8, 0.2, 0.6], dtype=np.float32),
        },
        meta_info={"reward_extra_keys": ["reward/anchor", "reward/anchor/applicable", "reward/quality"]},
    )

    sidecar.record(meta, data, "direct_preference")
    snapshot = sidecar.build_metrics_dataproto(meta)
    assert snapshot is not None
    assert "reward_valid_mask" in snapshot.batch
    torch.testing.assert_close(snapshot.batch["reward_valid_mask"], valid_mask)

    assert "reward_valid_mask" in tq_utils.diffusion_persisted_tq_fields("direct_preference")
    assert "reward_valid_mask" in tq_utils.diffusion_metric_tq_fields("direct_preference")

    metrics = compute_data_metrics_diffusion(data)
    # Row means over ONLY valid components: [0.4, 0.8, 0.6, 0.6] -> mean 0.6, min 0.4, max 0.8.
    assert metrics["critic/rewards/mean"] == pytest.approx(0.6)
    assert metrics["critic/rewards/min"] == pytest.approx(0.4)
    assert metrics["critic/rewards/max"] == pytest.approx(0.8)
    assert metrics["critic/reward/anchor/mean"] == pytest.approx(0.8)
    assert metrics["critic/reward/anchor/applicable/mean"] == pytest.approx(0.5)
    assert metrics["critic/reward/quality/mean"] == pytest.approx(0.5)

    # Direct numpy bool array and object bool list must both log cleanly.
    extra = compute_reward_extra_metrics_diffusion(
        {
            "reward/a/applicable": np.array([True, False, True, False], dtype=bool),
            "reward/b/applicable": [np.bool_(True), None, np.bool_(False)],
        }
    )
    assert extra["critic/reward/a/applicable/mean"] == pytest.approx(0.5)
    # Omitted applicable (None) defaults to True, so [True, None, False] -> 2/3.
    assert extra["critic/reward/b/applicable/mean"] == pytest.approx(2.0 / 3.0)


def test_omni_nft_rejects_per_uid_valid_mask_mismatch():
    scores = torch.tensor([[0.2, 0.4], [0.8, 0.6]])
    valid_mask = torch.tensor([[True, True], [False, True]], dtype=torch.bool)
    with pytest.raises(ValueError, match="invariant across rollouts"):
        diffusion_algos.OmniNFTLoss._compute_component_advantages(
            scores=scores,
            uid=["p0", "p0"],
            norm_by_std=True,
            global_std=True,
            valid_mask=valid_mask,
        )


def test_omni_nft_masked_global_std_and_ema_guard_with_step0_fallback():
    """Masked global_std excludes N/A zeros, falls back safely on step 0, and smooths sparse batches."""
    ema_state: dict[str, float] = {}
    uid = ["p0", "p0", "p1", "p1"]
    scores_step0 = torch.tensor(
        [
            [0.0, 0.2],
            [0.0, 0.8],
            [1.0, 0.1],
            [3.0, 0.9],
        ]
    )
    valid_step0 = torch.tensor(
        [
            [False, True],
            [False, True],
            [True, True],
            [True, True],
        ],
        dtype=torch.bool,
    )

    # Step 0 has only 1 applicable prompt (< 4) for component 0 and empty EMA -> safe batch_std fallback.
    adv0 = diffusion_algos.OmniNFTLoss._compute_component_advantages(
        scores=scores_step0,
        uid=uid,
        norm_by_std=True,
        global_std=True,
        valid_mask=valid_step0,
        reward_names=["rare", "dense"],
        std_ema_state=ema_state,
    )
    torch.testing.assert_close(adv0[:2, 0], torch.zeros(2))
    expected_std0 = torch.tensor([1.0, 3.0]).std(correction=0)
    assert ema_state["rare"] == pytest.approx(expected_std0.item())
    torch.testing.assert_close(adv0[2:, 0], torch.tensor([-1.0, 1.0]) / (expected_std0 + 1e-4))

    # Step 1 also has 1 applicable prompt (< 4) with a noisy 10x larger std -> EMA 0.9 damps spike.
    scores_step1 = torch.tensor(
        [
            [0.0, 0.2],
            [0.0, 0.8],
            [0.0, 0.1],
            [20.0, 0.9],
        ]
    )
    adv1 = diffusion_algos.OmniNFTLoss._compute_component_advantages(
        scores=scores_step1,
        uid=uid,
        norm_by_std=True,
        global_std=True,
        valid_mask=valid_step0,
        reward_names=["rare", "dense"],
        std_ema_state=ema_state,
    )
    expected_batch_std1 = torch.tensor([0.0, 20.0]).std(correction=0).item()
    expected_ema1 = 0.9 * expected_std0.item() + 0.1 * expected_batch_std1
    assert ema_state["rare"] == pytest.approx(expected_ema1)
    torch.testing.assert_close(adv1[2:, 0], torch.tensor([-10.0, 10.0]) / (expected_ema1 + 1e-4))

    # All-inapplicable column produces finite exact zeros without mutating EMA.
    prev_rare_ema = ema_state["rare"]
    all_false = torch.tensor([[False, True]] * 4, dtype=torch.bool)
    adv_none = diffusion_algos.OmniNFTLoss._compute_component_advantages(
        scores=scores_step1,
        uid=uid,
        norm_by_std=True,
        global_std=True,
        valid_mask=all_false,
        reward_names=["rare", "dense"],
        std_ema_state=ema_state,
    )
    torch.testing.assert_close(adv_none[:, 0], torch.zeros(4))
    assert ema_state["rare"] == prev_rare_ema


@pytest.mark.parametrize("norm", ["none", "l1", "l2"])
def test_routing_weight_norm_config_and_math(norm: str):
    cfg_dc = DiffusionAlgoConfig(routing_weight_norm=norm)
    assert cfg_dc.routing_weight_norm == norm

    scores = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [1.0, 2.0, 3.0],
            [-1.0, -2.0, -3.0],
        ]
    )
    valid_mask = torch.tensor(
        [
            [True, False, False],
            [True, False, False],
            [True, True, True],
            [True, True, True],
        ],
        dtype=torch.bool,
    )
    routing = {
        "r0": {"video": 1.0, "audio": 0.0},
        "r1": {"video": 2.0, "audio": 1.0},
        "r2": {"video": 2.0, "audio": 1.0},
    }
    batch = _make_omni_nft_batch(
        scores=scores,
        uid=["p0", "p0", "p1", "p1"],
        reward_names=["r0", "r1", "r2"],
        valid_mask=valid_mask,
    )
    config = _make_omni_nft_config(routing, routing_weight_norm=norm, norm_adv_by_std=False, adv_clip_max=10.0)
    out = diffusion_algos.OmniNFTLoss.prepare_actor_batch(batch, scores, config)

    # Row 0 (p0): only r0 active, centered adv = [1, 0, 0], video weights active = [1.0], audio = []
    # Row 2 (p1): all active, centered adv = [1, 2, 3], video raw = 1*1 + 2*2 + 2*3 = 11, audio raw = 1*2 + 1*3 = 5
    video_raw = torch.tensor([1.0, -1.0, 11.0, -11.0])
    audio_raw = torch.tensor([0.0, 0.0, 5.0, -5.0])
    if norm == "none":
        v_exp, a_exp = video_raw, audio_raw
    elif norm == "l1":
        v_exp = video_raw / torch.tensor([1.0, 1.0, 5.0, 5.0])
        a_exp = audio_raw / torch.tensor([1.0, 1.0, 2.0, 2.0])
    else:
        v_exp = video_raw / torch.tensor([1.0, 1.0, 3.0, 3.0])
        a_exp = audio_raw / torch.tensor([1.0, 1.0, math.sqrt(2.0), math.sqrt(2.0)])
    expected_mod_adv = torch.stack([v_exp, a_exp], dim=1)
    expected_prob = torch.clamp((expected_mod_adv / 10.0) / 2.0 + 0.5, 0.0, 1.0)
    torch.testing.assert_close(out.batch["reward_prob"][:, 0, :], expected_prob, rtol=1e-6, atol=1e-6)


def test_l2_routing_preserves_unit_modality_std_across_active_subsets():
    """L2 routing keeps Std(A^mod) == 1.0 for independent unit-variance active rewards."""
    gen = torch.Generator().manual_seed(123)
    n_samples = 20000
    adv = torch.randn(n_samples, 4, generator=gen)
    routing_matrix = torch.tensor([[1.0, 0.0], [0.5, 1.5], [2.0, 0.5], [0.75, 1.0]])

    for k_active in (1, 2, 3, 4):
        mask = torch.zeros(n_samples, 4, dtype=torch.bool)
        mask[:, :k_active] = True
        routed = diffusion_algos.OmniNFTLoss._route_component_advantages(
            adv * mask.float(),
            routing_matrix,
            valid_mask=mask,
            routing_weight_norm="l2",
        )
        assert routed[:, 0].std(correction=0).item() == pytest.approx(1.0, abs=0.03)
        if k_active >= 2:
            assert routed[:, 1].std(correction=0).item() == pytest.approx(1.0, abs=0.03)


def test_invalid_routing_weight_norm_rejected():
    with pytest.raises(ValueError, match="Invalid routing_weight_norm"):
        DiffusionAlgoConfig(routing_weight_norm="max")


def test_preserve_components_rejects_streaming_reward():
    config = OmegaConf.create(
        {
            "trainer": {"use_v1": True, "v1": {"trainer_mode": "sync"}},
            "algorithm": {"trainer_type": "policy_gradient"},
            "reward": {
                "aggregation": "preserve_components",
                "streaming": {"enabled": True, "prefer_local_workers": False},
                "models": {"quality": {"backend": "native", "offload": False}},
                "reward_model": {"enable_resource_pool": True},
            },
        }
    )
    with pytest.raises(ValueError, match="aggregation=weighted_sum"):
        named_streaming_enabled(config)


def test_unconditional_small_batch_keeps_exact_batch_std_across_steps():
    """Unconditional OmniNFT runs with < 4 prompts keep exact batch_std (default-off parity)."""
    ema_state: dict[str, float] = {}
    uid = ["p0", "p0", "p1", "p1"]
    all_valid = torch.ones((4, 1), dtype=torch.bool)

    scores0 = torch.tensor([[0.0], [2.0], [0.0], [2.0]])
    adv0 = diffusion_algos.OmniNFTLoss._compute_component_advantages(
        scores=scores0,
        uid=uid,
        norm_by_std=True,
        global_std=True,
        valid_mask=all_valid,
        reward_names=["quality"],
        std_ema_state=ema_state,
    )
    scores1 = torch.tensor([[0.0], [10.0], [0.0], [10.0]])
    adv1 = diffusion_algos.OmniNFTLoss._compute_component_advantages(
        scores=scores1,
        uid=uid,
        norm_by_std=True,
        global_std=True,
        valid_mask=all_valid,
        reward_names=["quality"],
        std_ema_state=ema_state,
    )
    expected_adv0 = diffusion_algos.OmniNFTLoss._compute_component_advantages(
        scores=scores0, uid=uid, norm_by_std=True, global_std=True
    )
    expected_adv1 = diffusion_algos.OmniNFTLoss._compute_component_advantages(
        scores=scores1, uid=uid, norm_by_std=True, global_std=True
    )
    torch.testing.assert_close(adv0, expected_adv0, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(adv1, expected_adv1, rtol=1e-6, atol=1e-6)


def test_step0_zero_variance_does_not_poison_ema_and_dense_batch_uses_batch_std():
    """Zero-std step-0 batch must not seed EMA=0; >=4 applicable prompts use batch_std while updating EMA."""
    ema_state: dict[str, float] = {}
    uid = ["p0", "p0", "p1", "p1"]
    valid_sparse = torch.tensor([[False], [False], [True], [True]], dtype=torch.bool)

    tied_scores = torch.tensor([[0.0], [0.0], [1.0], [1.0]])
    adv0 = diffusion_algos.OmniNFTLoss._compute_component_advantages(
        scores=tied_scores,
        uid=uid,
        norm_by_std=True,
        global_std=True,
        valid_mask=valid_sparse,
        reward_names=["rare"],
        std_ema_state=ema_state,
    )
    torch.testing.assert_close(adv0, torch.zeros_like(adv0))
    assert "rare" not in ema_state

    # Step 1 has real variance [0.0, 1.0] (std=0.5) -> must use 0.5, not 0.05!
    step1_scores = torch.tensor([[0.0], [0.0], [0.0], [1.0]])
    adv1 = diffusion_algos.OmniNFTLoss._compute_component_advantages(
        scores=step1_scores,
        uid=uid,
        norm_by_std=True,
        global_std=True,
        valid_mask=valid_sparse,
        reward_names=["rare"],
        std_ema_state=ema_state,
    )
    assert ema_state["rare"] == pytest.approx(0.5)
    torch.testing.assert_close(adv1[2:, 0], torch.tensor([-0.5, 0.5]) / (0.5 + 1e-4))

    # Step 2 has 4 applicable prompts (out of 5) -> uses batch_std directly AND updates EMA.
    uid5 = [f"q{i // 2}" for i in range(10)]
    valid5 = torch.tensor([[False]] * 2 + [[True]] * 8, dtype=torch.bool)
    scores5 = torch.tensor([[0.0], [0.0], [0.0], [4.0], [0.0], [4.0], [0.0], [4.0], [0.0], [4.0]])
    adv2 = diffusion_algos.OmniNFTLoss._compute_component_advantages(
        scores=scores5,
        uid=uid5,
        norm_by_std=True,
        global_std=True,
        valid_mask=valid5,
        reward_names=["rare"],
        std_ema_state=ema_state,
    )
    expected_batch_std2 = 2.0
    assert ema_state["rare"] == pytest.approx(0.9 * 0.5 + 0.1 * expected_batch_std2)
    torch.testing.assert_close(adv2[2:, 0], torch.tensor([-2.0, 2.0] * 4) / (expected_batch_std2 + 1e-4))


def test_per_group_std_unnormalized_all_inapplicable_prompt_and_nan_slot_safety():
    """Verify global_std=False, norm_by_std=False, all-inapplicable rows, and NaN N/A slot isolation."""
    scores = torch.tensor([[0.0, 0.0], [0.0, 0.0], [1.0, 2.0], [3.0, 6.0]])
    valid_mask = torch.tensor([[False, False], [False, False], [True, True], [True, True]], dtype=torch.bool)
    uid = ["p0", "p0", "p1", "p1"]
    for norm_by_std, global_std in ((False, True), (True, False)):
        adv = diffusion_algos.OmniNFTLoss._compute_component_advantages(
            scores=scores, uid=uid, norm_by_std=norm_by_std, global_std=global_std, valid_mask=valid_mask
        )
        assert torch.isfinite(adv).all()
        torch.testing.assert_close(adv[:2], torch.zeros(2, 2))

    # Direct metric call with NaN inside an N/A slot must stay finite via torch.where.
    scores_with_nan = torch.tensor([[float("nan"), float("nan")], [float("nan"), 0.8]])
    mask_nan = torch.tensor([[False, False], [False, True]], dtype=torch.bool)
    metrics = compute_data_metrics_diffusion(
        DataProto.from_dict(
            tensors={"sample_level_rewards": scores_with_nan, "reward_valid_mask": mask_nan},
            non_tensors={"uid": np.array(["p0", "p1"], dtype=object)},
        )
    )
    assert metrics["critic/rewards/mean"] == pytest.approx(0.8)


@pytest.mark.asyncio
async def test_multi_worker_groups_and_early_return_applicable_omission():
    """Disjoint worker groups merge applicable flags and omitted applicable defaults to True in metrics."""
    data = DataProto.from_dict(tensors={"responses": torch.zeros(2, 3, 2, 2, dtype=torch.uint8)})
    manager = object.__new__(OmniRewardLoopManager)
    manager._preserve_reward_components = True
    manager._reward_dispatch_batch_sizes = {}
    manager.config = OmegaConf.create({"reward": {"reward_functions": {"anchor": {}, "quality": {}}}})
    # Group 1 (anchor): early-returns {"applicable": False} on row 0 and omits "applicable" on row 1.
    group_anchor = AsyncMock(
        return_value=[
            {"reward_score": 0.0, "reward_extra_info": {"reward/anchor/applicable": False}},
            {"reward_score": 0.9, "reward_extra_info": {"reward/anchor": 0.9}},
        ]
    )
    group_quality = AsyncMock(
        return_value=[
            {"reward_score": 0.4, "reward_extra_info": {"reward/quality": 0.4}},
            {"reward_score": 0.6, "reward_extra_info": {"reward/quality": 0.6}},
        ]
    )
    manager._reward_worker_groups = {
        "anchor_group": [SimpleNamespace(compute_score_batch=SimpleNamespace(remote=group_anchor))],
        "quality_group": [SimpleNamespace(compute_score_batch=SimpleNamespace(remote=group_quality))],
    }

    output = await manager._compute_named_model_scores(data)
    torch.testing.assert_close(output.batch["rm_scores"], torch.tensor([[0.0, 0.4], [0.9, 0.6]]))
    torch.testing.assert_close(
        output.batch["reward_valid_mask"], torch.tensor([[False, True], [True, True]], dtype=torch.bool)
    )
    extra = compute_reward_extra_metrics_diffusion(
        {key: output.non_tensor_batch[key] for key in output.meta_info["reward_extra_keys"]}
    )
    assert extra["critic/reward/anchor/applicable/mean"] == pytest.approx(0.5)
    assert extra["critic/reward/anchor/mean"] == pytest.approx(0.9)

    # Explicit None for applicable must be rejected rather than coerced to True.
    bad_group = AsyncMock(
        return_value=[
            {"reward_score": 0.0, "reward_extra_info": {"reward/anchor/applicable": None, "reward/anchor": 0.5}},
            {"reward_score": 0.0, "reward_extra_info": {"reward/anchor": 0.5}},
        ]
    )
    manager._reward_worker_groups = {
        "anchor_group": [SimpleNamespace(compute_score_batch=SimpleNamespace(remote=bad_group))],
        "quality_group": [SimpleNamespace(compute_score_batch=SimpleNamespace(remote=group_quality))],
    }
    with pytest.raises(ValueError, match="applicability flag must be bool"):
        await manager._compute_named_model_scores(data)


def test_trainer_prepare_actor_batch_persists_ema_without_leaking_into_worker_batch():
    """Both V1 and V0 _prepare_actor_batch persist EMA across steps and strip reward_std_ema before worker RPC."""
    from verl_omni.trainer.diffusion.diffusion_trainer_utils import _to_diffusion_worker_tensordict
    from verl_omni.trainer.diffusion.ray_diffusion_trainer import DirectPreferenceRayTrainer
    from verl_omni.trainer.diffusion.v1.trainer_sync import PolicyGradientDiffusionTrainerV1Sync

    routing = {"rare": {"video": 1.0, "audio": 0.0}, "dense": {"video": 1.0, "audio": 1.0}}
    config = _make_omni_nft_config(routing, routing_weight_norm="l2")
    valid = torch.tensor([[False, True], [False, True], [True, True], [True, True]], dtype=torch.bool)
    uid = ["p0", "p0", "p1", "p1"]

    for trainer_cls in (PolicyGradientDiffusionTrainerV1Sync, DirectPreferenceRayTrainer):
        trainer = object.__new__(trainer_cls)
        trainer.config = config
        trainer._loss_fn = diffusion_algos.get_diffusion_loss_fn("omni_nft")

        scores0 = torch.tensor([[0.0, 0.2], [0.0, 0.8], [1.0, 0.1], [3.0, 0.9]])
        batch0 = _make_omni_nft_batch(scores=scores0, uid=uid, reward_names=["rare", "dense"], valid_mask=valid)
        out0 = trainer._prepare_actor_batch(batch0, scores0)
        assert "reward_std_ema" not in out0.meta_info
        assert "reward_std_ema" not in batch0.meta_info
        worker_td = _to_diffusion_worker_tensordict(out0)
        assert "reward_std_ema" not in worker_td.keys()
        assert trainer._reward_std_ema["rare"] == pytest.approx(1.0)

        scores1 = torch.tensor([[0.0, 0.2], [0.0, 0.8], [0.0, 0.1], [20.0, 0.9]])
        batch1 = _make_omni_nft_batch(scores=scores1, uid=uid, reward_names=["rare", "dense"], valid_mask=valid)
        out1 = trainer._prepare_actor_batch(batch1, scores1)
        assert "reward_std_ema" not in out1.meta_info
        assert trainer._reward_std_ema["rare"] == pytest.approx(0.9 * 1.0 + 0.1 * 10.0)


@pytest.mark.parametrize("bad_fps", [np.bool_(True), np.array(True), torch.tensor(True), float("nan"), -1.0])
def test_fps_validation_rejects_numpy_and_torch_booleans_and_handles_none_artifacts(bad_fps):
    frames = torch.zeros(2, 3, 4, 4, dtype=torch.uint8)
    with pytest.raises(ValueError, match="fps must be finite and positive"):
        resolve_video_reward_tensor(frames, {}, bad_fps)

    tensor, resolved = resolve_video_reward_tensor(frames, {"media_artifacts": None, "fps": 16.0}, "auto")
    assert torch.equal(tensor, frames)
    assert resolved == pytest.approx(16.0)


@pytest.mark.parametrize("loss_mode", ["diffusion_nft", "dpo", "dgpo", "awm", "crd", "diffusion_art"])
def test_non_omni_nft_losses_reject_non_default_routing_weight_norm(loss_mode: str):
    cfg = OmegaConf.create(
        {
            "algorithm": {"routing_weight_norm": "l2"},
            "actor_rollout_ref": {
                "actor": {},
                "model": {},
                "rollout": {"n": 2},
            },
            "trainer": {"n_gpus_per_node": 1, "nnodes": 1},
            "data": {"train_batch_size": 2},
        }
    )
    loss_fn = diffusion_algos.get_diffusion_loss_fn(loss_mode)
    with pytest.raises(ValueError, match="routing_weight_norm.*only supported by the omni_nft loss"):
        loss_fn.validate_trainer_config(cfg)

    # OmniNFT accepts l2 routing_weight_norm.
    diffusion_algos.get_diffusion_loss_fn("omni_nft").validate_trainer_config(cfg)


def test_v0_validation_aligns_conditional_reward_columns_across_batches():
    """Multi-batch V0 validation back-fills absent conditional keys and passes process_validation_metrics."""
    from verl.trainer.ppo.metric_utils import process_validation_metrics

    from verl_omni.trainer.diffusion.ray_diffusion_trainer import BaseRayDiffusionTrainer

    accum: dict[str, list] = {"reward": []}
    # Batch 0: anchor inapplicable everywhere -> reward/anchor omitted.
    accum["reward"].extend([0.4, 0.8])
    BaseRayDiffusionTrainer._extend_aligned_reward_extra_infos(
        accum,
        {
            "reward/quality": np.array([0.4, 0.8]),
            "reward/anchor/applicable": np.array([False, False], dtype=bool),
            "reward/anchor/reason": np.array(["no_ref", "no_ref"], dtype=object),
        },
        num_rows=2,
    )
    # Batch 1: anchor applicable -> reward/anchor present, reason absent.
    accum["reward"].extend([0.6, 0.7])
    BaseRayDiffusionTrainer._extend_aligned_reward_extra_infos(
        accum,
        {
            "reward/quality": np.array([0.6, 0.7]),
            "reward/anchor": np.array([0.9, 0.5]),
            "reward/anchor/applicable": np.array([True, True], dtype=bool),
        },
        num_rows=2,
    )

    assert all(len(col) == 4 for col in accum.values())
    assert accum["reward/anchor"] == [None, None, 0.9, 0.5]
    assert accum["reward/anchor/reason"] == ["no_ref", "no_ref", None, None]

    val_metrics = process_validation_metrics(["ds"] * 4, ["p0", "p0", "p1", "p1"], accum)
    assert val_metrics["ds"]["reward/anchor"]["mean@2"] == pytest.approx(0.7)
    assert val_metrics["ds"]["reward/anchor/applicable"]["mean@2"] == pytest.approx(0.5)

    # Early-return conditional scorers omit reward/*/applicable on applicable batches;
    # both back-fill and forward-fill across V0 and V1 must default absent applicable flags to True.
    from verl_omni.trainer.diffusion.v1.trainer_base import PolicyGradientDiffusionTrainerV1

    for trainer_cls in (BaseRayDiffusionTrainer, PolicyGradientDiffusionTrainerV1):
        # Forward-fill: batch 0 inapplicable, batch 1 omits applicable key.
        fwd: dict[str, list] = {"reward": [0.4, 0.8]}
        trainer_cls._extend_aligned_reward_extra_infos(
            fwd,
            {"reward/anchor/applicable": np.array([False, False], dtype=bool)},
            num_rows=2,
        )
        fwd["reward"].extend([0.6, 0.7])
        trainer_cls._extend_aligned_reward_extra_infos(
            fwd,
            {"reward/anchor": np.array([0.9, 0.5])},
            num_rows=2,
        )
        assert fwd["reward/anchor/applicable"] == [False, False, True, True]
        fwd_metrics = process_validation_metrics(["ds"] * 4, ["p0", "p0", "p1", "p1"], fwd)
        assert fwd_metrics["ds"]["reward/anchor/applicable"]["mean@2"] == pytest.approx(0.5)

        # Back-fill: batch 0 omits applicable key, batch 1 inapplicable.
        bwd: dict[str, list] = {"reward": [0.6, 0.7]}
        trainer_cls._extend_aligned_reward_extra_infos(
            bwd,
            {"reward/anchor": np.array([0.9, 0.5])},
            num_rows=2,
        )
        bwd["reward"].extend([0.4, 0.8])
        trainer_cls._extend_aligned_reward_extra_infos(
            bwd,
            {"reward/anchor/applicable": np.array([False, False], dtype=bool)},
            num_rows=2,
        )
        assert bwd["reward/anchor/applicable"] == [True, True, False, False]
        bwd_metrics = process_validation_metrics(["ds"] * 4, ["p0", "p0", "p1", "p1"], bwd)
        assert bwd_metrics["ds"]["reward/anchor/applicable"]["mean@2"] == pytest.approx(0.5)
