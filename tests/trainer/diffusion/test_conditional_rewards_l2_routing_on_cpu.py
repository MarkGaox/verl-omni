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
    adv_clip_max: float | None = 2.5,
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
    assert metrics["critic/rewards/mean"] == pytest.approx(0.6)
    assert metrics["critic/rewards/min"] == pytest.approx(0.4)
    assert metrics["critic/rewards/max"] == pytest.approx(0.8)
    assert metrics["critic/reward/anchor/mean"] == pytest.approx(0.8)
    assert metrics["critic/reward/anchor/applicable/mean"] == pytest.approx(0.5)
    assert metrics["critic/reward/quality/mean"] == pytest.approx(0.5)

    extra = compute_reward_extra_metrics_diffusion(
        {
            "reward/a/applicable": np.array([True, False, True, False], dtype=bool),
            "reward/b/applicable": [np.bool_(True), None, np.bool_(False)],
        }
    )
    assert extra["critic/reward/a/applicable/mean"] == pytest.approx(0.5)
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
    scores = torch.tensor([[0.0, 0.0], [0.0, 0.0], [1.0, 2.0], [3.0, 6.0]])
    valid_mask = torch.tensor([[False, False], [False, False], [True, True], [True, True]], dtype=torch.bool)
    uid = ["p0", "p0", "p1", "p1"]
    for norm_by_std, global_std in ((False, True), (True, False)):
        adv = diffusion_algos.OmniNFTLoss._compute_component_advantages(
            scores=scores, uid=uid, norm_by_std=norm_by_std, global_std=global_std, valid_mask=valid_mask
        )
        assert torch.isfinite(adv).all()
        torch.testing.assert_close(adv[:2], torch.zeros(2, 2))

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
    data = DataProto.from_dict(tensors={"responses": torch.zeros(2, 3, 2, 2, dtype=torch.uint8)})
    manager = object.__new__(OmniRewardLoopManager)
    manager._preserve_reward_components = True
    manager._reward_dispatch_batch_sizes = {}
    manager.config = OmegaConf.create({"reward": {"reward_functions": {"anchor": {}, "quality": {}}}})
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

    diffusion_algos.get_diffusion_loss_fn("omni_nft").validate_trainer_config(cfg)


def test_v0_validation_aligns_conditional_reward_columns_across_batches():
    from verl.trainer.ppo.metric_utils import process_validation_metrics

    from verl_omni.trainer.diffusion.ray_diffusion_trainer import BaseRayDiffusionTrainer

    accum: dict[str, list] = {"reward": []}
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

    from verl_omni.trainer.diffusion.v1.trainer_base import PolicyGradientDiffusionTrainerV1

    for trainer_cls in (BaseRayDiffusionTrainer, PolicyGradientDiffusionTrainerV1):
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


@pytest.mark.asyncio
async def test_sub_reward_named_applicable_and_errors_not_misclassified():
    from verl.trainer.ppo.metric_utils import process_validation_metrics

    from verl_omni.trainer.diffusion.ray_diffusion_trainer import BaseRayDiffusionTrainer
    from verl_omni.trainer.diffusion.v1.trainer_base import PolicyGradientDiffusionTrainerV1

    data = DataProto.from_dict(tensors={"responses": torch.zeros(2, 3, 2, 2, dtype=torch.uint8)})
    manager = object.__new__(OmniRewardLoopManager)
    manager._preserve_reward_components = True
    manager._reward_dispatch_batch_sizes = {}
    manager.config = OmegaConf.create({"reward": {"reward_functions": {"applicable": {}, "errors": {}}}})
    compute = AsyncMock(
        return_value=[
            {
                "reward_score": 0.0,
                "reward_extra_info": {
                    "reward/applicable/applicable": False,
                    "reward/errors/applicable": False,
                },
            },
            {
                "reward_score": 0.6,
                "reward_extra_info": {
                    "reward/applicable": 0.2,
                    "reward/applicable/applicable": True,
                    "reward/errors": 0.4,
                    "reward/errors/applicable": True,
                },
            },
        ]
    )
    manager._reward_worker_groups = {"g": [SimpleNamespace(compute_score_batch=SimpleNamespace(remote=compute))]}

    output = await manager._compute_named_model_scores(data)
    assert output.non_tensor_batch["reward/applicable"].tolist() == [None, pytest.approx(0.2)]
    assert output.non_tensor_batch["reward/errors"].tolist() == [None, pytest.approx(0.4)]

    train_metrics = compute_reward_extra_metrics_diffusion(
        {key: output.non_tensor_batch[key] for key in output.meta_info["reward_extra_keys"]}
    )
    assert train_metrics["critic/reward/applicable/mean"] == pytest.approx(0.2)
    assert train_metrics["critic/reward/applicable/applicable/mean"] == pytest.approx(0.5)
    assert train_metrics["critic/reward/errors/mean"] == pytest.approx(0.4)
    assert "critic/reward/errors/count" not in train_metrics

    for trainer_cls in (BaseRayDiffusionTrainer, PolicyGradientDiffusionTrainerV1):
        accum: dict[str, list] = {"reward": [0.0]}
        trainer_cls._extend_aligned_reward_extra_infos(
            accum, {"reward/applicable/applicable": np.array([False], dtype=bool)}, num_rows=1
        )
        accum["reward"].extend([0.2])
        trainer_cls._extend_aligned_reward_extra_infos(
            accum,
            {
                "reward/applicable": np.array([0.2]),
                "reward/applicable/applicable": np.array([True], dtype=bool),
            },
            num_rows=1,
        )
        assert accum["reward/applicable"] == [None, pytest.approx(0.2)]
        val_metrics = process_validation_metrics(["ds", "ds"], ["p0", "p1"], accum)
        assert val_metrics["ds"]["reward/applicable"]["mean@1"] == pytest.approx(0.2)


@pytest.mark.asyncio
async def test_sequence_diagnostic_omitted_on_inapplicable_sample_does_not_crash(monkeypatch):
    import ray
    from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics

    from verl_omni.agent_loop.composite_agent_loop import CompositeAgentLoopWorker, _InternalARAgentLoopOutput
    from verl_omni.agent_loop.diffusion_agent_loop import (
        DiffusionAgentLoopManager,
        DiffusionAgentLoopWorker,
        _InternalDiffusionAgentLoopOutput,
    )

    res0 = {
        "reward_score": 0.0,
        "reward_extra_info": {"reward/anchor/applicable": False, "reward/combined": 0.0},
    }
    res1 = {
        "reward_score": 0.9,
        "reward_extra_info": {
            "reward/anchor": 0.9,
            "reward/anchor/applicable": True,
            "reward/anchor/frame_scores": [0.8, 1.0],
            "reward/combined": 0.9,
        },
    }

    manager = object.__new__(OmniRewardLoopManager)
    manager._preserve_reward_components = True
    manager._reward_dispatch_batch_sizes = {}
    manager.config = OmegaConf.create({"reward": {"reward_functions": {"anchor": {}}}})
    compute = AsyncMock(return_value=[res0, res1])
    manager._reward_worker_groups = {"all": [SimpleNamespace(compute_score_batch=SimpleNamespace(remote=compute))]}
    data = DataProto.from_dict(tensors={"responses": torch.zeros(2, 3, 4, 4, dtype=torch.uint8)})
    named_out = await manager._compute_named_model_scores(data)
    assert named_out.non_tensor_batch["reward/anchor/frame_scores"].shape == (2,)
    assert named_out.non_tensor_batch["reward/anchor/frame_scores"].tolist() == [None, [0.8, 1.0]]

    legacy_mgr = object.__new__(OmniRewardLoopManager)
    legacy_mgr.multi_reward_model_manager = SimpleNamespace(models={})
    legacy_mgr.reward_model_manager = None
    legacy_mgr.reward_manager_cls = MultiVisualRewardManager
    legacy_mgr.reward_loop_workers = [SimpleNamespace(compute_score_batch=SimpleNamespace(remote=lambda _c: "ref"))]
    monkeypatch.setattr(ray, "get", lambda _refs: [[res0, res1]])
    legacy_out = legacy_mgr.compute_rm_score(data)
    assert legacy_out.non_tensor_batch["reward/anchor/frame_scores"].tolist() == [None, [0.8, 1.0]]

    worker = object.__new__(DiffusionAgentLoopWorker)
    worker.max_prompt_embed_length = 8

    def _diff_item(res: dict) -> _InternalDiffusionAgentLoopOutput:
        return _InternalDiffusionAgentLoopOutput(
            prompt_ids=torch.zeros(1, 4, dtype=torch.long),
            response_diffusion_output=torch.zeros(1, 3, 4, 4, dtype=torch.uint8),
            response_logprobs=None,
            reward_score=res["reward_score"],
            num_turns=1,
            metrics=AgentLoopMetrics(),
            extra_fields={"reward_extra_info": res["reward_extra_info"]},
        )

    post_dp = worker._postprocess([_diff_item(res0), _diff_item(res1)])
    assert post_dp.non_tensor_batch["reward/anchor/frame_scores"].tolist() == [None, [0.8, 1.0]]

    dp_w0 = worker._postprocess([_diff_item(res1), _diff_item(res1)])
    dp_w1 = worker._postprocess([_diff_item(res0), _diff_item(res0)])

    def _fake_worker(dp: DataProto) -> SimpleNamespace:
        async def _remote(_chunk: DataProto) -> DataProto:
            return dp

        return SimpleNamespace(generate_sequences=SimpleNamespace(remote=_remote))

    loop_mgr = object.__new__(DiffusionAgentLoopManager)
    loop_mgr.agent_loop_workers = [_fake_worker(dp_w0), _fake_worker(dp_w1)]
    prompts = DataProto.from_dict(tensors={"prompts": torch.zeros(4, 4, dtype=torch.long)})
    concat_dp = await DiffusionAgentLoopManager.generate_sequences.__wrapped__(loop_mgr, prompts)
    assert concat_dp.non_tensor_batch["reward/anchor/frame_scores"].tolist() == [
        [0.8, 1.0],
        [0.8, 1.0],
        None,
        None,
    ]

    comp_worker = object.__new__(CompositeAgentLoopWorker)
    ar_dp = comp_worker._postprocess_ar(
        [
            _InternalARAgentLoopOutput(
                prompt_ids=torch.zeros(1, 2, dtype=torch.long),
                response_ids=torch.zeros(1, 2, dtype=torch.long),
                response_mask=torch.ones(1, 2, dtype=torch.long),
                refined_prompt="p",
                input_ids=torch.zeros(1, 4, dtype=torch.long),
                position_ids=torch.arange(4, dtype=torch.long).unsqueeze(0),
                attention_mask=torch.ones(1, 4, dtype=torch.long),
                ar_reward_score=res["reward_score"],
                num_turns=1,
                metrics=AgentLoopMetrics(),
                extra_fields={"reward_extra_info": res["reward_extra_info"], "text_encoder_responses": "p"},
            )
            for res in (res0, res1)
        ]
    )
    assert ar_dp.non_tensor_batch["reward/anchor/frame_scores"].tolist() == [None, [0.8, 1.0]]


@pytest.mark.asyncio
async def test_multi_worker_diffusion_and_composite_agent_loop_managers_align_conditional_rewards():
    from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics

    from verl_omni.agent_loop.composite_agent_loop import (
        CompositeAgentLoopManager,
        CompositeAgentLoopWorker,
        _InternalARAgentLoopOutput,
    )
    from verl_omni.agent_loop.diffusion_agent_loop import (
        DiffusionAgentLoopManager,
        DiffusionAgentLoopWorker,
        _InternalDiffusionAgentLoopOutput,
    )
    from verl_omni.trainer.diffusion.ray_diffusion_trainer import (
        BaseRayDiffusionTrainer,
        CompositePolicyGradientRayTrainer,
    )

    assert BaseRayDiffusionTrainer._builtin_agent_loop_manager(object()) is DiffusionAgentLoopManager
    assert CompositePolicyGradientRayTrainer._builtin_agent_loop_manager(object()) is CompositeAgentLoopManager

    diff_worker = object.__new__(DiffusionAgentLoopWorker)
    diff_worker.max_prompt_embed_length = 8

    def _diff_out(score: float, extra_info: dict) -> _InternalDiffusionAgentLoopOutput:
        return _InternalDiffusionAgentLoopOutput(
            prompt_ids=torch.zeros(1, 4, dtype=torch.long),
            response_diffusion_output=torch.zeros(1, 3, 4, 4, dtype=torch.uint8),
            response_logprobs=None,
            reward_score=score,
            num_turns=1,
            metrics=AgentLoopMetrics(),
            extra_fields={"reward_extra_info": extra_info},
        )

    def _fake_worker(result: object) -> SimpleNamespace:
        async def _remote(_chunk: DataProto) -> object:
            return result

        return SimpleNamespace(generate_sequences=SimpleNamespace(remote=_remote))

    dp_w0 = diff_worker._postprocess(
        [
            _diff_out(0.4, {"reward/quality": 0.4, "reward/anchor/applicable": False, "reward/combined": 0.4}),
            _diff_out(0.8, {"reward/quality": 0.8, "reward/anchor/applicable": False, "reward/combined": 0.8}),
        ]
    )
    dp_w1 = diff_worker._postprocess(
        [
            _diff_out(
                1.4,
                {
                    "reward/quality": 0.5,
                    "reward/anchor": 0.9,
                    "reward/anchor/applicable": True,
                    "reward/combined": 1.4,
                },
            ),
            _diff_out(
                1.1,
                {
                    "reward/quality": 0.6,
                    "reward/anchor": 0.5,
                    "reward/anchor/applicable": True,
                    "reward/combined": 1.1,
                },
            ),
        ]
    )
    mgr = object.__new__(DiffusionAgentLoopManager)
    mgr.agent_loop_workers = [_fake_worker(dp_w0), _fake_worker(dp_w1)]
    prompts = DataProto.from_dict(tensors={"prompts": torch.zeros(4, 4, dtype=torch.long)})
    merged = await DiffusionAgentLoopManager.generate_sequences.__wrapped__(mgr, prompts)
    assert merged.meta_info["reward_extra_keys"] == [
        "reward/anchor",
        "reward/anchor/applicable",
        "reward/combined",
        "reward/quality",
    ]
    assert merged.non_tensor_batch["reward/anchor"].tolist() == [None, None, pytest.approx(0.9), pytest.approx(0.5)]
    assert merged.non_tensor_batch["reward/anchor/applicable"].tolist() == [False, False, True, True]

    dp_b0 = diff_worker._postprocess([_diff_out(0.8, {"reward/anchor": 0.8, "reward/combined": 0.8})])
    dp_b1 = diff_worker._postprocess([_diff_out(0.0, {"reward/anchor/applicable": False, "reward/combined": 0.0})])
    mgr_b = object.__new__(DiffusionAgentLoopManager)
    mgr_b.agent_loop_workers = [_fake_worker(dp_b0), _fake_worker(dp_b1)]
    prompts_b = DataProto.from_dict(tensors={"prompts": torch.zeros(2, 4, dtype=torch.long)})
    merged_b = await DiffusionAgentLoopManager.generate_sequences.__wrapped__(mgr_b, prompts_b)
    assert merged_b.non_tensor_batch["reward/anchor"].tolist() == [pytest.approx(0.8), None]
    assert merged_b.non_tensor_batch["reward/anchor/applicable"].tolist() == [True, False]

    comp_worker = object.__new__(CompositeAgentLoopWorker)

    def _ar_out(score: float, extra_info: dict) -> _InternalARAgentLoopOutput:
        return _InternalARAgentLoopOutput(
            prompt_ids=torch.zeros(1, 2, dtype=torch.long),
            response_ids=torch.zeros(1, 2, dtype=torch.long),
            response_mask=torch.ones(1, 2, dtype=torch.long),
            refined_prompt="p",
            input_ids=torch.zeros(1, 4, dtype=torch.long),
            position_ids=torch.arange(4, dtype=torch.long).unsqueeze(0),
            attention_mask=torch.ones(1, 4, dtype=torch.long),
            ar_reward_score=score,
            num_turns=1,
            metrics=AgentLoopMetrics(),
            extra_fields={"reward_extra_info": extra_info, "text_encoder_responses": "p"},
        )

    ar_w0 = comp_worker._postprocess_ar([_ar_out(0.8, {"reward/ar": 0.8, "reward/anchor": 0.8})])
    ar_w1 = comp_worker._postprocess_ar([_ar_out(0.0, {"reward/ar": 0.0, "reward/anchor/applicable": False})])
    comp_mgr = object.__new__(CompositeAgentLoopManager)
    comp_mgr.agent_loop_workers = [_fake_worker((ar_w0, dp_b0)), _fake_worker((ar_w1, dp_b1))]
    ar_batch, diff_batch = await CompositeAgentLoopManager.generate_sequences.__wrapped__(comp_mgr, prompts_b)
    assert ar_batch.non_tensor_batch["reward/anchor"].tolist() == [pytest.approx(0.8), None]
    assert ar_batch.non_tensor_batch["reward/anchor/applicable"].tolist() == [True, False]
    assert diff_batch.non_tensor_batch["reward/anchor"].tolist() == [pytest.approx(0.8), None]
    assert diff_batch.non_tensor_batch["reward/anchor/applicable"].tolist() == [True, False]


@pytest.mark.asyncio
async def test_non_named_reward_loop_manager_handles_conditional_rewards_sync_and_async(monkeypatch):
    import ray

    out_app = {
        "reward_score": 0.8,
        "reward_extra_info": {"reward/speech": 0.8, "reward/speech/applicable": True, "reward/combined": 0.8},
    }
    out_app_omit = {
        "reward_score": 0.8,
        "reward_extra_info": {"reward/speech": 0.8, "reward/combined": 0.8},
    }
    out_na = {
        "reward_score": 0.0,
        "reward_extra_info": {"reward/speech/applicable": False, "reward/combined": 0.0},
    }

    lifecycle: list[str] = []
    mgr = object.__new__(OmniRewardLoopManager)
    mgr.multi_reward_model_manager = SimpleNamespace(models={})
    mgr.reward_model_manager = SimpleNamespace(
        wake_up=lambda: lifecycle.append("wake"),
        sleep=lambda: lifecycle.append("sleep"),
    )
    mgr.reward_manager_cls = MultiVisualRewardManager
    mgr.reward_loop_workers = [SimpleNamespace(compute_score_batch=SimpleNamespace(remote=lambda _c: "ref"))]
    batch = DataProto.from_dict(tensors={"responses": torch.zeros(2, 3, 4, 4, dtype=torch.uint8)})

    monkeypatch.setattr(ray, "get", lambda _refs: [[out_app, out_na]])
    res_a = mgr.compute_rm_score(batch)
    assert res_a.non_tensor_batch["reward/speech"].tolist() == [pytest.approx(0.8), None]
    assert res_a.non_tensor_batch["reward/speech/applicable"].tolist() == [True, False]

    monkeypatch.setattr(ray, "get", lambda _refs: [[out_na, out_app]])
    res_b = mgr.compute_rm_score(batch)
    assert "reward/speech" in res_b.meta_info["reward_extra_keys"]
    assert res_b.non_tensor_batch["reward/speech"].tolist() == [None, pytest.approx(0.8)]
    assert res_b.non_tensor_batch["reward/speech/applicable"].tolist() == [False, True]

    monkeypatch.setattr(ray, "get", lambda _refs: [[out_na, out_app_omit]])
    res_c = await mgr.async_compute_rm_score(batch)
    assert res_c.non_tensor_batch["reward/speech"].tolist() == [None, pytest.approx(0.8)]
    assert res_c.non_tensor_batch["reward/speech/applicable"].tolist() == [False, True]
    assert lifecycle == ["wake", "sleep", "wake", "sleep", "wake", "sleep"]


def test_routing_weight_norm_rejected_on_non_omni_nft_trainers_and_invalid_values() -> None:
    from verl_omni.trainer.diffusion.ray_diffusion_trainer import PolicyGradientRayTrainer
    from verl_omni.trainer.diffusion.v1.trainer_sync import PolicyGradientDiffusionTrainerV1Sync
    from verl_omni.utils.misc.config import validate_config

    cfg_dir = os.path.abspath("verl_omni/trainer/config")
    unsupported_cases = [
        ("policy_gradient", "flow_grpo", "l2", []),
        ("policy_gradient", "dance_grpo", "l2", []),
        ("policy_gradient", "flow_dppo", "l2", []),
        ("policy_gradient", "grpo_guard", "l2", []),
        ("policy_gradient", "omni_nft", "l2", []),
        (
            "composite_policy_gradient",
            "dual_grpo",
            "l1",
            [
                "actor_rollout_ref.model.train_ar=true",
                "actor_rollout_ref.model.model_type=diffusion_composite_model",
                "actor_rollout_ref.rollout.agent.default_agent_loop=composite_single_turn_agent",
                "trainer.v1.sampler.drop_incomplete_groups=true",
            ],
        ),
        (
            "distillation",
            "tdm",
            "l2",
            [
                "algorithm.distillation_method=tdm",
                "actor_rollout_ref.model.algorithm=tdm",
                "actor_rollout_ref.model.lora_rank=8",
                "actor_rollout_ref.model.policy_state_adapters=[default,fake]",
                "trainer.n_gpus_per_node=4",
                "data.train_batch_size=4",
                "actor_rollout_ref.actor.ppo_mini_batch_size=4",
                "actor_rollout_ref.rollout.n=1",
                "actor_rollout_ref.rollout.pipeline.num_inference_steps=4",
                "actor_rollout_ref.rollout.algo.sde_window_size=4",
                "actor_rollout_ref.rollout.algo.sde_window_range=[0,4]",
                "actor_rollout_ref.rollout.algo.noise_level=0.0",
                "actor_rollout_ref.rollout.pipeline.guidance_scale=1.0",
            ],
        ),
    ]
    for trainer_type, loss_mode, norm, extra in unsupported_cases:
        with initialize_config_dir(config_dir=cfg_dir, version_base=None):
            cfg = compose(
                config_name="diffusion_trainer",
                overrides=[
                    f"algorithm.trainer_type={trainer_type}",
                    f"actor_rollout_ref.actor.diffusion_loss.loss_mode={loss_mode}",
                    f"algorithm.routing_weight_norm={norm}",
                    *extra,
                ],
            )
        with pytest.raises(ValueError, match="routing_weight_norm.*only supported by the omni_nft loss"):
            validate_config(cfg)
        with pytest.raises(ValueError, match="routing_weight_norm.*only supported by the omni_nft loss"):
            PolicyGradientDiffusionTrainerV1Sync(cfg)
        with pytest.raises(ValueError, match="routing_weight_norm.*only supported by the omni_nft loss"):
            PolicyGradientRayTrainer(cfg, None, {}, None)

    for bad_norm in ("l3", "max", None):
        bad_omni_cfg = OmegaConf.create(
            {
                "algorithm": {"trainer_type": "direct_preference", "routing_weight_norm": bad_norm},
                "actor_rollout_ref": {
                    "actor": {"diffusion_loss": {"loss_mode": "omni_nft"}},
                    "model": {},
                    "rollout": {"n": 2},
                },
            }
        )
        with pytest.raises(ValueError, match="Invalid routing_weight_norm"):
            diffusion_algos.OmniNFTLoss.validate_trainer_config(bad_omni_cfg)

    with initialize_config_dir(config_dir=cfg_dir, version_base=None):
        valid_cfg = compose(
            config_name="diffusion_trainer",
            overrides=[
                "algorithm.trainer_type=direct_preference",
                "actor_rollout_ref.actor.diffusion_loss.loss_mode=omni_nft",
                "algorithm.routing_weight_norm=l2",
            ],
        )
    validate_config(valid_cfg)
    diffusion_algos.OmniNFTLoss.validate_trainer_config(valid_cfg)


def test_composite_ar_conditional_rewards_unpack_extract_and_postprocess() -> None:
    from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics
    from verl.trainer.ppo.metric_utils import process_validation_metrics

    from verl_omni.agent_loop.composite_agent_loop import CompositeAgentLoopWorker, _InternalARAgentLoopOutput
    from verl_omni.trainer.diffusion.diffusion_trainer_utils import extract_reward
    from verl_omni.trainer.diffusion.ray_diffusion_trainer import CompositePolicyGradientRayTrainer
    from verl_omni.trainer.diffusion.v1.trainer_base import PolicyGradientDiffusionTrainerV1
    from verl_omni.trainer.diffusion.v1.trainer_sync import PolicyGradientDiffusionTrainerV1Sync

    ar_batch = DataProto.from_dict(
        tensors={"rm_scores": torch.tensor([[0.9], [0.0]])},
        non_tensors={
            "reward_extra_info": np.array(
                [
                    {"reward/combined": 0.9, "reward/anchor": 0.9},
                    {"reward/combined": 0.0, "reward/anchor/applicable": False},
                ],
                dtype=object,
            )
        },
    )
    PolicyGradientDiffusionTrainerV1._unpack_ar_reward_extra_info(ar_batch)
    _, ar_extra = extract_reward(ar_batch)
    accum: dict[str, list] = {"reward": [0.9, 0.0]}
    PolicyGradientDiffusionTrainerV1._extend_aligned_reward_extra_infos(accum, ar_extra, num_rows=2)
    assert accum["reward/anchor/applicable"] == [True, False]
    val_metrics = process_validation_metrics(["ds", "ds"], ["p0", "p1"], accum)
    assert val_metrics["ds"]["reward/anchor/applicable"]["mean@1"] == pytest.approx(0.5)

    for trainer_cls in (CompositePolicyGradientRayTrainer, PolicyGradientDiffusionTrainerV1Sync):
        trainer = object.__new__(trainer_cls)
        batch_reward = DataProto.from_dict(
            tensors={"rm_scores": torch.tensor([[0.4], [0.5], [1.0], [1.2]])},
            non_tensors={
                "reward/combined": np.array([0.4, 0.5, 1.0, 1.2], dtype=np.float32),
                "reward/anchor": np.array([None, None, 0.6, 0.8], dtype=object),
                "reward/anchor/applicable": np.array([False, False, True, True], dtype=bool),
            },
            meta_info={"reward_extra_keys": ["reward/combined", "reward/anchor", "reward/anchor/applicable"]},
        )
        ar_out = DataProto.from_dict(tensors={"responses": torch.zeros(2, 4, dtype=torch.long)})
        trainer._extract_ar_reward_tensor(batch_reward, ar_out, avg_size=2)
        assert ar_out.non_tensor_batch["reward/anchor"].tolist() == [None, pytest.approx(0.7)]
        assert ar_out.non_tensor_batch["reward/anchor/applicable"].tolist() == [False, True]
        assert ar_out.meta_info["reward_extra_keys"].count("reward/combined") == 1

        batch_reward_ar = DataProto.from_dict(
            tensors={"rm_scores": torch.tensor([[0.4], [0.5], [1.0], [1.2]])},
            non_tensors={
                "reward/combined": np.array([0.4, 0.5, 1.0, 1.2], dtype=np.float32),
                "reward/ar": np.array([None, None, 0.6, 0.8], dtype=object),
                "reward/ar/applicable": np.array([False, False, True, True], dtype=bool),
            },
            meta_info={"reward_extra_keys": ["reward/combined", "reward/ar", "reward/ar/applicable"]},
        )
        ar_cond = DataProto.from_dict(tensors={"responses": torch.zeros(2, 4, dtype=torch.long)})
        trainer._extract_ar_reward_tensor(batch_reward_ar, ar_cond, avg_size=2)
        torch.testing.assert_close(ar_cond.batch["rm_scores"], torch.tensor([[0.0], [0.7]]))
        assert ar_cond.non_tensor_batch["reward/ar"].tolist() == [None, pytest.approx(0.7)]
        assert ar_cond.non_tensor_batch["reward/ar/applicable"].tolist() == [False, True]

    cworker = object.__new__(CompositeAgentLoopWorker)
    cworker.reward_loop_worker_handles = [object()]
    output_obj = SimpleNamespace(ar_reward_score=None)
    ar_internal = SimpleNamespace(ar_reward_score=None, extra_fields={})
    cworker._apply_ar_reward_from_diffusion_internals(
        output_obj,
        ar_internal,
        [
            SimpleNamespace(
                extra_fields={"reward_extra_info": {"reward/combined": 0.4, "reward/anchor/applicable": False}}
            ),
            SimpleNamespace(
                extra_fields={
                    "reward_extra_info": {
                        "reward/combined": 1.2,
                        "reward/anchor": 0.8,
                        "reward/anchor/applicable": True,
                    }
                }
            ),
        ],
    )
    assert output_obj.ar_reward_score == pytest.approx(0.8)
    assert ar_internal.extra_fields["reward_extra_info"]["reward/anchor"] == pytest.approx(0.8)

    ar_dp = cworker._postprocess_ar(
        [
            _InternalARAgentLoopOutput(
                prompt_ids=torch.zeros(1, 2, dtype=torch.long),
                response_ids=torch.zeros(1, 2, dtype=torch.long),
                response_mask=torch.ones(1, 2, dtype=torch.long),
                refined_prompt="p",
                input_ids=torch.zeros(1, 4, dtype=torch.long),
                position_ids=torch.arange(4, dtype=torch.long).unsqueeze(0),
                attention_mask=torch.ones(1, 4, dtype=torch.long),
                ar_reward_score=0.8,
                num_turns=1,
                metrics=AgentLoopMetrics(),
                extra_fields={
                    "reward_extra_info": {"reward/ar": 0.8, "reward/anchor": 0.8},
                    "text_encoder_responses": "p",
                },
            ),
            _InternalARAgentLoopOutput(
                prompt_ids=torch.zeros(1, 2, dtype=torch.long),
                response_ids=torch.zeros(1, 2, dtype=torch.long),
                response_mask=torch.ones(1, 2, dtype=torch.long),
                refined_prompt="p",
                input_ids=torch.zeros(1, 4, dtype=torch.long),
                position_ids=torch.arange(4, dtype=torch.long).unsqueeze(0),
                attention_mask=torch.ones(1, 4, dtype=torch.long),
                ar_reward_score=0.0,
                num_turns=1,
                metrics=AgentLoopMetrics(),
                extra_fields={
                    "reward_extra_info": {"reward/ar": 0.0, "reward/anchor/applicable": False},
                    "text_encoder_responses": "p",
                },
            ),
        ]
    )
    assert ar_dp.meta_info["reward_extra_keys"] == ["reward/anchor", "reward/anchor/applicable", "reward/ar"]
    assert ar_dp.non_tensor_batch["reward/anchor"].tolist() == [pytest.approx(0.8), None]
    assert ar_dp.non_tensor_batch["reward/anchor/applicable"].tolist() == [True, False]


@pytest.mark.asyncio
async def test_fps_validation_rejects_object_bool_arrays_and_non_string_auto():
    from verl_omni.reward_loop.reward_manager.multi import _validate_required_fps

    frames = torch.zeros(4, 3, 4, 4, dtype=torch.uint8)
    bad_inputs = [
        np.array(True, dtype=object),
        np.array([True], dtype=object),
        np.array([np.array(True, dtype=object)], dtype=object),
        np.array(["auto"]),
        np.array(["auto", "auto"]),
    ]
    for bad_fps in bad_inputs:
        with pytest.raises(ValueError, match="fps must be finite and positive"):
            _validate_required_fps("av", bad_fps)
        with pytest.raises(ValueError, match="fps must be finite and positive"):
            resolve_video_reward_tensor(frames, {"fps": 24.0}, bad_fps)

    obj_bool = np.array(True, dtype=object)
    with pytest.raises(ArtifactContractError, match="fps='auto'"):
        resolve_video_reward_tensor(frames, {"fps": obj_bool}, "auto")

    model = SimpleNamespace(infer=AsyncMock(return_value=torch.zeros((1, 3))))
    with pytest.raises(ArtifactContractError, match="fps='auto'"):
        await videoalign.compute_score(
            reward_model=model,
            solution_image=frames,
            ground_truth="a video",
            extra_info={"fps": obj_bool},
            fps="auto",
        )
    model.infer.assert_not_awaited()

    _, resolved = resolve_video_reward_tensor(frames, {"fps": np.array(24.0, dtype=object)}, "auto")
    assert resolved == pytest.approx(24.0)


def test_routing_weight_norm_validation_handles_base_config_subclasses() -> None:
    from verl.trainer.config.algorithm import AlgoConfig

    from verl_omni.trainer.config.algorithm import OmniAlgoConfig
    from verl_omni.utils.misc.config import validate_config, validate_routing_weight_norm
    from verl_omni.workers.config.diffusion.actor import DiffusionActorConfig, DiffusionLossConfig
    from verl_omni.workers.config.omni import OmniActorConfig

    cfg_omni_default = SimpleNamespace(
        algorithm=OmniAlgoConfig(),
        trainer=SimpleNamespace(resume_mode="disable", total_training_steps=None),
        actor_rollout_ref=SimpleNamespace(actor=SimpleNamespace()),
    )
    validate_config(cfg_omni_default)
    assert validate_routing_weight_norm(cfg_omni_default) == "none"

    cfg_algo_default = SimpleNamespace(
        algorithm=AlgoConfig(),
        actor_rollout_ref=SimpleNamespace(actor=SimpleNamespace()),
    )
    diffusion_algos.OmniNFTLoss.validate_trainer_config(cfg_algo_default)
    assert validate_routing_weight_norm(cfg_algo_default) == "none"

    omni_actor = OmniActorConfig(rollout_n=1, ppo_mini_batch_size=1, ppo_micro_batch_size_per_gpu=1)
    cfg_omni_l2 = SimpleNamespace(
        algorithm=DiffusionAlgoConfig(trainer_type="direct_preference", routing_weight_norm="l2"),
        actor_rollout_ref=SimpleNamespace(actor=omni_actor),
    )
    with pytest.raises(ValueError, match="routing_weight_norm.*only supported by the omni_nft loss"):
        validate_routing_weight_norm(cfg_omni_l2)

    cfg_diffusion_l2 = SimpleNamespace(
        algorithm=DiffusionAlgoConfig(trainer_type="direct_preference", routing_weight_norm="l2"),
        actor_rollout_ref=SimpleNamespace(
            actor=DiffusionActorConfig(
                strategy="fsdp2",
                rollout_n=1,
                diffusion_loss=DiffusionLossConfig(loss_mode="omni_nft"),
            )
        ),
    )
    assert validate_routing_weight_norm(cfg_diffusion_l2) == "l2"
    diffusion_algos.OmniNFTLoss.validate_trainer_config(cfg_diffusion_l2)

    cfg_null_norm = OmegaConf.create({"algorithm": {"routing_weight_norm": None}})
    with pytest.raises(ValueError, match="Invalid routing_weight_norm"):
        validate_routing_weight_norm(cfg_null_norm)


def test_omninft_validation_errors_do_not_mutate_std_ema() -> None:
    from verl_omni.trainer.diffusion.ray_diffusion_trainer import DirectPreferenceRayTrainer
    from verl_omni.trainer.diffusion.v1.trainer_sync import PolicyGradientDiffusionTrainerV1Sync

    scores = torch.tensor([[0.0, 0.2], [0.0, 0.8], [1.0, 0.1], [3.0, 0.9]])
    valid_mask = torch.tensor(
        [[False, True], [False, True], [True, True], [True, True]],
        dtype=torch.bool,
    )
    uid = ["p0", "p0", "p1", "p1"]
    full_routing = {"rare": {"video": 1.0, "audio": 0.0}, "dense": {"video": 1.0, "audio": 1.0}}

    for trainer_cls in (DirectPreferenceRayTrainer, PolicyGradientDiffusionTrainerV1Sync):
        for initial_ema in ({}, {"rare": 2.5}):
            trainer_short = object.__new__(trainer_cls)
            trainer_short._loss_fn = diffusion_algos.get_diffusion_loss_fn("omni_nft")
            trainer_short._reward_std_ema = dict(initial_ema)
            trainer_short.config = _make_omni_nft_config(
                {"rare": {"video": 1.0, "audio": 0.0}},
                routing_weight_norm="l2",
            )
            short_batch = _make_omni_nft_batch(scores=scores, uid=uid, reward_names=["rare"], valid_mask=valid_mask)
            with pytest.raises(ValueError, match="routing matrix must have shape"):
                trainer_short._prepare_actor_batch(short_batch, scores)
            assert trainer_short._reward_std_ema == initial_ema

            trainer_bad_norm = object.__new__(trainer_cls)
            trainer_bad_norm._loss_fn = diffusion_algos.get_diffusion_loss_fn("omni_nft")
            trainer_bad_norm._reward_std_ema = dict(initial_ema)
            trainer_bad_norm.config = _make_omni_nft_config(full_routing, routing_weight_norm="invalid")
            full_batch = _make_omni_nft_batch(
                scores=scores,
                uid=uid,
                reward_names=["rare", "dense"],
                valid_mask=valid_mask,
            )
            with pytest.raises(ValueError, match="Invalid routing_weight_norm"):
                trainer_bad_norm._prepare_actor_batch(full_batch, scores)
            assert trainer_bad_norm._reward_std_ema == initial_ema

    for bad_names in (["rare"], ["rare", "dense", "extra"]):
        for initial_ema in ({}, {"rare": 2.5}):
            ema_state = dict(initial_ema)
            with pytest.raises(ValueError, match="reward_names count"):
                diffusion_algos.OmniNFTLoss._compute_component_advantages(
                    scores=scores,
                    uid=uid,
                    norm_by_std=True,
                    global_std=True,
                    valid_mask=valid_mask,
                    reward_names=bad_names,
                    std_ema_state=ema_state,
                )
            assert ema_state == initial_ema


def test_composite_ar_reward_errors_preserve_true_error_rate_and_nonzero_count() -> None:
    from verl.trainer.ppo.metric_utils import process_validation_metrics

    from verl_omni.agent_loop.composite_agent_loop import CompositeAgentLoopWorker
    from verl_omni.trainer.diffusion.diffusion_trainer_utils import (
        extend_aligned_reward_extra_infos,
        extract_ar_reward_tensor,
    )

    batch_reward = DataProto.from_dict(
        tensors={"rm_scores": torch.tensor([[0.0], [0.0], [1.0], [1.0], [1.0], [1.0], [1.0], [1.0]])},
        non_tensors={
            "reward/combined": np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            "reward/ar": np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            "reward/ar/errors": np.array([1, 1, None, None, None, None, None, None], dtype=object),
        },
        meta_info={"reward_extra_keys": ["reward/combined", "reward/ar", "reward/ar/errors"]},
    )
    pre_detach_metrics = compute_reward_extra_metrics_diffusion(
        {"reward/ar/errors": batch_reward.non_tensor_batch["reward/ar/errors"]}
    )
    assert pre_detach_metrics == {
        "critic/reward/ar/errors/count": 2,
        "critic/reward/ar/errors/mean": pytest.approx(0.25),
    }

    ar_batch = DataProto.from_dict(tensors={"responses": torch.zeros(2, 4, dtype=torch.long)})
    extract_ar_reward_tensor(batch_reward, ar_batch, avg_size=4)
    ar_errors_col = ar_batch.non_tensor_batch["reward/ar/errors"]
    assert ar_errors_col.tolist() == [pytest.approx(0.5), pytest.approx(0.0)]

    ar_train_metrics = compute_reward_extra_metrics_diffusion({"reward/ar/errors": ar_errors_col})
    assert ar_train_metrics == {
        "critic/reward/ar/errors/count": 1,
        "critic/reward/ar/errors/mean": pytest.approx(0.25),
    }
    assert compute_reward_extra_metrics_diffusion({"reward/ar/errors": np.array([0.0, 0.0])}) == {
        "critic/reward/ar/errors/count": 0,
        "critic/reward/ar/errors/mean": pytest.approx(0.0),
    }

    accum: dict[str, list] = {"reward": [0.5, 1.0]}
    extend_aligned_reward_extra_infos(accum, {"reward/ar/errors": ar_errors_col}, num_rows=2)
    ar_val_metrics = process_validation_metrics(["ds", "ds"], ["p0", "p1"], accum)
    assert ar_val_metrics["ds"]["reward/ar/errors"]["mean@1"] == pytest.approx(0.25)

    worker = object.__new__(CompositeAgentLoopWorker)
    worker.reward_loop_worker_handles = [object()]
    output_obj = SimpleNamespace(ar_reward_score=None)
    ar_internal = SimpleNamespace(ar_reward_score=None, extra_fields={})
    worker._apply_ar_reward_from_diffusion_internals(
        output_obj,
        ar_internal,
        [
            SimpleNamespace(
                extra_fields={
                    "reward_extra_info": {
                        "reward/combined": 0.0,
                        "reward/opt": 0.0,
                        "reward/opt/errors": 1,
                        "reward/errors": 0.8,
                    }
                }
            ),
            SimpleNamespace(extra_fields={"reward_extra_info": {"reward/combined": 1.0, "reward/opt": 1.0}}),
            SimpleNamespace(extra_fields={"reward_extra_info": {"reward/combined": 1.0, "reward/opt": 1.0}}),
            SimpleNamespace(extra_fields={"reward_extra_info": {"reward/combined": 1.0, "reward/opt": 1.0}}),
        ],
    )
    assert ar_internal.extra_fields["reward_extra_info"]["reward/opt/errors"] == pytest.approx(0.25)
    assert ar_internal.extra_fields["reward_extra_info"]["reward/errors"] == pytest.approx(0.8)


def test_omni_trainers_and_launchers_reject_routing_weight_norm(monkeypatch: pytest.MonkeyPatch) -> None:
    import ray
    import verl.trainer.config
    from omegaconf import open_dict

    from verl_omni.trainer import main_diffusion_v1, main_omni
    from verl_omni.trainer.omni.ray_omni_trainer import OmniDirectPreferenceRayTrainer, OmniPPOTrainerSync
    from verl_omni.trainer.omni.ray_omni_trainer_colocate_async import OmniPPOTrainerColocateAsync
    from verl_omni.trainer.omni.ray_omni_trainer_separate_async import OmniPPOTrainerSeparateAsync

    cfg_dir = os.path.abspath("verl_omni/trainer/config")
    verl_cfg_dir = verl.trainer.config.__path__[0]

    for norm in ("l2", "l1", "invalid", None):
        dp_cfg = OmegaConf.create(
            {
                "algorithm": {
                    "trainer_type": "direct_preference",
                    "sample_source": "offline",
                    "routing_weight_norm": norm,
                },
                "actor_rollout_ref": {
                    "hybrid_engine": True,
                    "model": {"model_type": "omni_model", "lora_rank": 0},
                    "actor": {
                        "omni_loss": {"loss_mode": "dpo"},
                        "diffusion_loss": {"loss_mode": "omni_nft"},
                    },
                },
                "data": {"train_batch_size": 4},
                "trainer": {"device": "cpu"},
            }
        )
        with pytest.raises(ValueError, match="routing_weight_norm"):
            OmniDirectPreferenceRayTrainer(dp_cfg)

    with initialize_config_dir(config_dir=cfg_dir, version_base=None):
        sync_cfg = compose(
            config_name="omni_trainer",
            overrides=[
                f"++hydra.searchpath=[file://{verl_cfg_dir}]",
                "actor_rollout_ref.model.path=/tmp/dummy",
            ],
        )
        coloc_cfg = compose(
            config_name="omni_trainer",
            overrides=[
                f"++hydra.searchpath=[file://{verl_cfg_dir}]",
                "trainer.v1.trainer_mode=omni_colocate_async",
                "actor_rollout_ref.model.path=/tmp/dummy",
            ],
        )
        sep_cfg = compose(
            config_name="omni_trainer",
            overrides=[
                f"++hydra.searchpath=[file://{verl_cfg_dir}]",
                "trainer.v1.trainer_mode=omni_separate_async",
                "actor_rollout_ref.model.path=/tmp/dummy",
                "actor_rollout_ref.rollout.nnodes=1",
                "actor_rollout_ref.rollout.n_gpus_per_node=1",
                "actor_rollout_ref.rollout.checkpoint_engine.backend=nccl",
                "data.train_batch_size=32",
                "actor_rollout_ref.actor.ppo_mini_batch_size=8",
            ],
        )
        diff_v1_cfg = compose(
            config_name="diffusion_trainer",
            overrides=[
                "algorithm.trainer_type=policy_gradient",
                "actor_rollout_ref.actor.diffusion_loss.loss_mode=flow_grpo",
                "algorithm.routing_weight_norm=l2",
            ],
        )

    launch_calls: list[object] = []
    monkeypatch.setattr(main_omni, "launch_ray_task_runner", lambda *args, **kwargs: launch_calls.append(args))

    for norm in ("l2", "l1", "invalid", None):
        for trainer_cls, base_cfg in (
            (OmniPPOTrainerSync, sync_cfg),
            (OmniPPOTrainerColocateAsync, coloc_cfg),
            (OmniPPOTrainerSeparateAsync, sep_cfg),
        ):
            cfg_copy = OmegaConf.create(OmegaConf.to_container(base_cfg, resolve=False))
            with open_dict(cfg_copy):
                cfg_copy.algorithm.routing_weight_norm = norm
            with pytest.raises(ValueError, match="routing_weight_norm"):
                trainer_cls(cfg_copy)
        cfg_omni_launch = OmegaConf.create(OmegaConf.to_container(sync_cfg, resolve=False))
        with open_dict(cfg_omni_launch):
            cfg_omni_launch.algorithm.routing_weight_norm = norm
        with pytest.raises(ValueError, match="routing_weight_norm"):
            main_omni.run_omni(cfg_omni_launch)
    assert launch_calls == []

    ray_init_calls: list[object] = []
    monkeypatch.setattr(ray, "is_initialized", lambda: False)
    monkeypatch.setattr(ray, "init", lambda *args, **kwargs: ray_init_calls.append(kwargs))
    with pytest.raises(ValueError, match="routing_weight_norm"):
        main_diffusion_v1.run_diffusion_v1(diff_v1_cfg)
    assert ray_init_calls == []


def test_omninft_ema_transactional_on_error_and_immune_to_nonfinite_scores() -> None:
    scores_ok = torch.tensor([[1.0, 0.2], [3.0, 0.8], [0.0, 0.1], [0.0, 0.9]])
    mask = torch.tensor([[True, True], [True, True], [False, True], [False, True]], dtype=torch.bool)
    uid = ["p0", "p0", "p1", "p1"]
    routing = {"rare": {"video": 1.0, "audio": 0.0}, "dense": {"video": 1.0, "audio": 1.0}}

    ema_before = {"rare": 2.0}
    ema_state = dict(ema_before)
    bad_cfg = _make_omni_nft_config(routing, routing_weight_norm="l2", adv_clip_max=None)
    batch = _make_omni_nft_batch(scores=scores_ok, uid=uid, reward_names=["rare", "dense"], valid_mask=mask)
    with pytest.raises(TypeError):
        diffusion_algos.OmniNFTLoss.prepare_actor_batch(batch, scores_ok, bad_cfg, std_ema_state=ema_state)
    assert ema_state == ema_before

    good_cfg = _make_omni_nft_config(routing, routing_weight_norm="l2", adv_clip_max=2.5)
    diffusion_algos.OmniNFTLoss.prepare_actor_batch(batch, scores_ok, good_cfg, std_ema_state=ema_state)
    assert ema_state["rare"] == pytest.approx(0.9 * 2.0 + 0.1 * 1.0)
    assert "dense" in ema_state

    for bad_value in (float("nan"), float("inf")):
        scores_bad = torch.tensor([[bad_value, 0.2], [0.5, 0.8], [0.0, 0.1], [0.0, 0.9]])

        seeded_ema = {"rare": 2.0}
        diffusion_algos.OmniNFTLoss._compute_component_advantages(
            scores=scores_bad,
            uid=uid,
            norm_by_std=True,
            global_std=True,
            valid_mask=mask,
            reward_names=["rare", "dense"],
            std_ema_state=seeded_ema,
        )
        assert seeded_ema["rare"] == pytest.approx(2.0)
        adv_next = diffusion_algos.OmniNFTLoss._compute_component_advantages(
            scores=scores_ok,
            uid=uid,
            norm_by_std=True,
            global_std=True,
            valid_mask=mask,
            reward_names=["rare", "dense"],
            std_ema_state=seeded_ema,
        )
        assert torch.isfinite(adv_next).all()
        assert seeded_ema["rare"] == pytest.approx(1.9)
        torch.testing.assert_close(adv_next[:2, 0], torch.tensor([-1.0, 1.0]) / (1.9 + 1e-4))

        unseeded_ema: dict[str, float] = {}
        diffusion_algos.OmniNFTLoss._compute_component_advantages(
            scores=scores_bad,
            uid=uid,
            norm_by_std=True,
            global_std=True,
            valid_mask=mask,
            reward_names=["rare", "dense"],
            std_ema_state=unseeded_ema,
        )
        assert "rare" not in unseeded_ema
        adv_after_unseeded = diffusion_algos.OmniNFTLoss._compute_component_advantages(
            scores=scores_ok,
            uid=uid,
            norm_by_std=True,
            global_std=True,
            valid_mask=mask,
            reward_names=["rare", "dense"],
            std_ema_state=unseeded_ema,
        )
        assert torch.isfinite(adv_after_unseeded).all()
        assert unseeded_ema["rare"] == pytest.approx(1.0)

    corrupted_ema = {"rare": float("nan")}
    adv_healed = diffusion_algos.OmniNFTLoss._compute_component_advantages(
        scores=scores_ok,
        uid=uid,
        norm_by_std=True,
        global_std=True,
        valid_mask=mask,
        reward_names=["rare", "dense"],
        std_ema_state=corrupted_ema,
    )
    assert torch.isfinite(adv_healed).all()
    assert corrupted_ema["rare"] == pytest.approx(1.0)
