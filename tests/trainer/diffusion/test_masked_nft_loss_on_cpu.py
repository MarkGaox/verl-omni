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

import pytest
import torch
from tensordict import TensorDict

from verl_omni.pipelines.ltx2_flow_grpo.common import apply_x0_cfg
from verl_omni.trainer.diffusion import diffusion_algos
from verl_omni.workers.config.diffusion.actor import DiffusionActorConfig, DiffusionLossConfig


def _nft_config(*, loss_mode: str = "diffusion_nft", **loss_overrides: object) -> DiffusionActorConfig:
    return DiffusionActorConfig(
        strategy="fsdp2",
        rollout_n=1,
        diffusion_loss=DiffusionLossConfig(loss_mode=loss_mode, **loss_overrides),
    )


def _make_branch(seed: int, batch_size: int = 3, seq_len: int = 6, channels: int = 4) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    x0 = torch.randn(batch_size, seq_len, channels, generator=gen)
    xt = torch.randn(batch_size, seq_len, channels, generator=gen)
    t_expanded = torch.rand(batch_size, seq_len, 1, generator=gen) * 0.8 + 0.1
    old_prediction = torch.randn(batch_size, seq_len, channels, generator=gen)
    forward_prediction = (old_prediction + 0.05 * torch.randn(batch_size, seq_len, channels, generator=gen)).detach()
    ref_forward_prediction = torch.randn(batch_size, seq_len, channels, generator=gen)
    reward_prob = torch.linspace(0.2, 0.8, batch_size)
    return {
        "forward_prediction": forward_prediction,
        "old_prediction": old_prediction,
        "ref_forward_prediction": ref_forward_prediction,
        "x0": x0,
        "xt": xt,
        "t_expanded": t_expanded,
        "reward_prob": reward_prob,
    }


def test_diffusion_nft_none_mask_is_bit_identical():
    config = _nft_config(loss_mode="diffusion_nft", ref_kl_coef=0.5, adv_clip_max=2.0)
    base = _make_branch(seed=1)

    pred_a = base["forward_prediction"].clone().requires_grad_(True)
    loss_a, metrics_a = diffusion_algos.DiffusionNFTLoss.compute_loss(
        **{**base, "forward_prediction": pred_a},
        config=config,
    )
    loss_a.backward()

    pred_b = base["forward_prediction"].clone().requires_grad_(True)
    loss_b, metrics_b = diffusion_algos.DiffusionNFTLoss.compute_loss(
        **{**base, "forward_prediction": pred_b},
        config=config,
        loss_mask=None,
    )
    loss_b.backward()

    torch.testing.assert_close(loss_b, loss_a, rtol=0.0, atol=0.0)
    torch.testing.assert_close(pred_b.grad, pred_a.grad, rtol=0.0, atol=0.0)
    assert metrics_b == metrics_a


@pytest.mark.parametrize("mask_channels", [1, 4])
@pytest.mark.parametrize("mask_dtype", [torch.bool, torch.float32])
def test_diffusion_nft_mask_matches_sliced_unmasked_tokens(mask_channels: int, mask_dtype: torch.dtype):
    config = _nft_config(loss_mode="diffusion_nft", ref_kl_coef=0.25, adv_clip_max=2.5)
    base = _make_branch(seed=7, batch_size=3, seq_len=6, channels=4)
    locked = 2

    mask = torch.ones((3, 6, mask_channels), dtype=mask_dtype)
    mask[:, :locked, :] = 0

    pred_masked = base["forward_prediction"].clone().requires_grad_(True)
    loss_masked, metrics_masked = diffusion_algos.DiffusionNFTLoss.compute_loss(
        **{**base, "forward_prediction": pred_masked},
        config=config,
        loss_mask=mask,
    )
    loss_masked.backward()

    sliced = {
        key: value[:, locked:] if value.ndim == 3 else value
        for key, value in base.items()
        if key != "forward_prediction"
    }
    pred_sliced = base["forward_prediction"][:, locked:].clone().requires_grad_(True)
    loss_sliced, metrics_sliced = diffusion_algos.DiffusionNFTLoss.compute_loss(
        forward_prediction=pred_sliced,
        **sliced,
        config=config,
    )
    loss_sliced.backward()

    torch.testing.assert_close(loss_masked, loss_sliced, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(pred_masked.grad[:, locked:], pred_sliced.grad, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(
        pred_masked.grad[:, :locked],
        torch.zeros_like(pred_masked.grad[:, :locked]),
        rtol=0.0,
        atol=0.0,
    )
    for key in metrics_sliced:
        assert metrics_masked[key] == pytest.approx(metrics_sliced[key], rel=1e-5, abs=1e-6), key


@pytest.mark.parametrize("mask_channels", [1, 4])
def test_omni_nft_mask_matches_sliced_unmasked_tokens(mask_channels: int):
    config = _nft_config(loss_mode="omni_nft", video_ref_kl_coef=0.3, audio_ref_kl_coef=0.1, adv_clip_max=2.0)
    video = _make_branch(seed=13, batch_size=3, seq_len=5, channels=4)
    audio = _make_branch(seed=19, batch_size=3, seq_len=4, channels=4)

    video_mask = torch.ones((3, 5, mask_channels), dtype=torch.bool)
    video_mask[:, :2, :] = False
    audio_mask = torch.ones((3, 4, mask_channels), dtype=torch.float32)
    audio_mask[:, :1, :] = 0.0

    v_pred = video["forward_prediction"].clone().requires_grad_(True)
    a_pred = audio["forward_prediction"].clone().requires_grad_(True)
    loss_masked, metrics_masked = diffusion_algos.OmniNFTLoss.compute_loss(
        video_forward_prediction=v_pred,
        video_old_prediction=video["old_prediction"],
        video_ref_forward_prediction=video["ref_forward_prediction"],
        video_x0=video["x0"],
        video_xt=video["xt"],
        video_t_expanded=video["t_expanded"],
        video_reward_prob=video["reward_prob"],
        audio_forward_prediction=a_pred,
        audio_old_prediction=audio["old_prediction"],
        audio_ref_forward_prediction=audio["ref_forward_prediction"],
        audio_x0=audio["x0"],
        audio_xt=audio["xt"],
        audio_t_expanded=audio["t_expanded"],
        audio_reward_prob=audio["reward_prob"],
        config=config,
        video_loss_mask=video_mask,
        audio_loss_mask=audio_mask,
    )
    loss_masked.backward()

    v_pred_sliced = video["forward_prediction"][:, 2:].clone().requires_grad_(True)
    a_pred_sliced = audio["forward_prediction"][:, 1:].clone().requires_grad_(True)
    loss_sliced, metrics_sliced = diffusion_algos.OmniNFTLoss.compute_loss(
        video_forward_prediction=v_pred_sliced,
        video_old_prediction=video["old_prediction"][:, 2:],
        video_ref_forward_prediction=video["ref_forward_prediction"][:, 2:],
        video_x0=video["x0"][:, 2:],
        video_xt=video["xt"][:, 2:],
        video_t_expanded=video["t_expanded"][:, 2:],
        video_reward_prob=video["reward_prob"],
        audio_forward_prediction=a_pred_sliced,
        audio_old_prediction=audio["old_prediction"][:, 1:],
        audio_ref_forward_prediction=audio["ref_forward_prediction"][:, 1:],
        audio_x0=audio["x0"][:, 1:],
        audio_xt=audio["xt"][:, 1:],
        audio_t_expanded=audio["t_expanded"][:, 1:],
        audio_reward_prob=audio["reward_prob"],
        config=config,
    )
    loss_sliced.backward()

    torch.testing.assert_close(loss_masked, loss_sliced, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(v_pred.grad[:, 2:], v_pred_sliced.grad, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(v_pred.grad[:, :2], torch.zeros_like(v_pred.grad[:, :2]), rtol=0.0, atol=0.0)
    torch.testing.assert_close(a_pred.grad[:, 1:], a_pred_sliced.grad, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(a_pred.grad[:, :1], torch.zeros_like(a_pred.grad[:, :1]), rtol=0.0, atol=0.0)
    for key in metrics_sliced:
        assert metrics_masked[key] == pytest.approx(metrics_sliced[key], rel=1e-5, abs=1e-6), key


def test_partial_zero_rows_do_not_dilute_active_rows():
    config = _nft_config(loss_mode="diffusion_nft", ref_kl_coef=0.5, adv_clip_max=2.0)
    base = _make_branch(seed=23, batch_size=3, seq_len=5, channels=4)
    mask = torch.ones((3, 5, 1), dtype=torch.bool)
    mask[1] = False

    pred_full = base["forward_prediction"].clone().requires_grad_(True)
    loss_full, metrics_full = diffusion_algos.DiffusionNFTLoss.compute_loss(
        **{**base, "forward_prediction": pred_full},
        config=config,
        loss_mask=mask,
    )
    loss_full.backward()

    keep = [0, 2]
    pred_active = base["forward_prediction"][keep].clone().requires_grad_(True)
    loss_active, metrics_active = diffusion_algos.DiffusionNFTLoss.compute_loss(
        forward_prediction=pred_active,
        old_prediction=base["old_prediction"][keep],
        ref_forward_prediction=base["ref_forward_prediction"][keep],
        x0=base["x0"][keep],
        xt=base["xt"][keep],
        t_expanded=base["t_expanded"][keep],
        reward_prob=base["reward_prob"][keep],
        config=config,
    )
    loss_active.backward()

    torch.testing.assert_close(loss_full, loss_active, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(pred_full.grad[keep], pred_active.grad, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(pred_full.grad[1], torch.zeros_like(pred_full.grad[1]), rtol=0.0, atol=0.0)
    for key in metrics_active:
        assert metrics_full[key] == pytest.approx(metrics_active[key], rel=1e-5, abs=1e-6), key


def test_all_zero_microbatch_returns_fsdp_safe_zero_loss():
    nft_cfg = _nft_config(loss_mode="diffusion_nft", ref_kl_coef=0.5)
    base = _make_branch(seed=31, batch_size=2, seq_len=4, channels=3)
    zero_mask = torch.zeros((2, 4, 1), dtype=torch.bool)

    pred = base["forward_prediction"].clone().requires_grad_(True)
    loss, metrics = diffusion_algos.DiffusionNFTLoss.compute_loss(
        **{**base, "forward_prediction": pred},
        config=nft_cfg,
        loss_mask=zero_mask,
    )
    assert loss.requires_grad
    assert loss.item() == 0.0
    assert all(value == 0.0 for value in metrics.values())
    loss.backward()
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()
    torch.testing.assert_close(pred.grad, torch.zeros_like(pred), rtol=0.0, atol=0.0)

    omni_cfg = _nft_config(loss_mode="omni_nft", video_ref_kl_coef=0.2, audio_ref_kl_coef=0.2)
    video = _make_branch(seed=37, batch_size=2, seq_len=4, channels=3)
    audio = _make_branch(seed=41, batch_size=2, seq_len=3, channels=3)
    v_pred = video["forward_prediction"].clone().requires_grad_(True)
    a_pred = audio["forward_prediction"].clone().requires_grad_(True)
    omni_loss, omni_metrics = diffusion_algos.OmniNFTLoss.compute_loss(
        video_forward_prediction=v_pred,
        video_old_prediction=video["old_prediction"],
        video_ref_forward_prediction=video["ref_forward_prediction"],
        video_x0=video["x0"],
        video_xt=video["xt"],
        video_t_expanded=video["t_expanded"],
        video_reward_prob=video["reward_prob"],
        audio_forward_prediction=a_pred,
        audio_old_prediction=audio["old_prediction"],
        audio_ref_forward_prediction=audio["ref_forward_prediction"],
        audio_x0=audio["x0"],
        audio_xt=audio["xt"],
        audio_t_expanded=audio["t_expanded"],
        audio_reward_prob=audio["reward_prob"],
        config=omni_cfg,
        video_loss_mask=torch.zeros((2, 4, 1), dtype=torch.bool),
        audio_loss_mask=torch.ones((2, 3, 1), dtype=torch.bool),
    )
    assert omni_loss.requires_grad
    assert omni_metrics["actor/video/policy_loss"] == 0.0
    assert omni_metrics["actor/audio/policy_loss"] > 0.0
    omni_loss.backward()
    assert v_pred.grad is not None and a_pred.grad is not None
    torch.testing.assert_close(v_pred.grad, torch.zeros_like(v_pred), rtol=0.0, atol=0.0)
    assert torch.isfinite(a_pred.grad).all() and a_pred.grad.abs().sum() > 0


@pytest.mark.parametrize("mask_source", ["model_output", "data"])
def test_callable_dispatch_reads_optional_loss_masks(mask_source: str):
    config = _nft_config(loss_mode="omni_nft")
    video = _make_branch(seed=43, batch_size=2, seq_len=4, channels=3)
    audio = _make_branch(seed=47, batch_size=2, seq_len=3, channels=3)
    v_mask = torch.tensor([[[0], [1], [1], [1]], [[0], [0], [1], [1]]], dtype=torch.bool)
    a_mask = torch.tensor([[[1], [1], [0]], [[1], [1], [1]]], dtype=torch.bool)

    model_output = {
        **{f"video_{k}": v for k, v in video.items() if k != "reward_prob"},
        **{f"audio_{k}": v for k, v in audio.items() if k != "reward_prob"},
    }
    data_fields = {"reward_prob": torch.stack([video["reward_prob"], audio["reward_prob"]], dim=1)}
    if mask_source == "model_output":
        model_output["video_loss_mask"] = v_mask
        model_output["audio_loss_mask"] = a_mask
    else:
        data_fields["video_loss_mask"] = v_mask
        data_fields["audio_loss_mask"] = a_mask

    loss_fn = diffusion_algos.get_diffusion_loss_fn("omni_nft")
    result = loss_fn(config=config, model_output=model_output, data=TensorDict(data_fields, batch_size=[2]))
    expected_loss, expected_metrics = diffusion_algos.OmniNFTLoss.compute_loss(
        **{k: v for k, v in model_output.items() if not k.endswith("_loss_mask")},
        video_reward_prob=video["reward_prob"],
        audio_reward_prob=audio["reward_prob"],
        config=config,
        video_loss_mask=v_mask,
        audio_loss_mask=a_mask,
    )
    torch.testing.assert_close(result.loss, expected_loss, rtol=0.0, atol=0.0)
    assert result.metrics == expected_metrics


@pytest.mark.parametrize(
    ("bad_mask", "match"),
    [
        (torch.ones(2, 4), "must match target ndim"),
        (torch.ones(3, 4, 1), "must match target ndim and batch size"),
        (torch.ones(2, 5, 1), "not broadcastable"),
        (torch.tensor([[[-1.0], [1.0], [1.0], [1.0]], [[1.0], [1.0], [1.0], [1.0]]]), "non-negative"),
        (torch.tensor([[[float("nan")], [1.0], [1.0], [1.0]], [[1.0], [1.0], [1.0], [1.0]]]), "finite"),
    ],
)
def test_invalid_loss_mask_raises(bad_mask: torch.Tensor, match: str):
    config = _nft_config(loss_mode="diffusion_nft")
    base = _make_branch(seed=53, batch_size=2, seq_len=4, channels=3)
    with pytest.raises(ValueError, match=match):
        diffusion_algos.DiffusionNFTLoss.compute_loss(**base, config=config, loss_mask=bad_mask)


def test_complex_loss_mask_raises_type_error():
    config = _nft_config(loss_mode="diffusion_nft")
    base = _make_branch(seed=59, batch_size=2, seq_len=4, channels=3)
    with pytest.raises(TypeError, match="real-valued or boolean"):
        diffusion_algos.DiffusionNFTLoss.compute_loss(
            **base, config=config, loss_mask=torch.ones(2, 4, 1).to(torch.cfloat)
        )


def test_all_ones_and_small_weighted_mask_scale_invariance():
    config = _nft_config(loss_mode="diffusion_nft", ref_kl_coef=0.4, adv_clip_max=2.0)
    base = _make_branch(seed=61, batch_size=2, seq_len=4, channels=3)

    pred_ref = base["forward_prediction"].clone().requires_grad_(True)
    loss_ref, metrics_ref = diffusion_algos.DiffusionNFTLoss.compute_loss(
        **{**base, "forward_prediction": pred_ref},
        config=config,
    )
    loss_ref.backward()

    for mask_val in (1.0, 0.05):
        mask = torch.full((2, 4, 3), mask_val, dtype=torch.float32, requires_grad=True)
        pred_w = base["forward_prediction"].clone().requires_grad_(True)
        loss_w, metrics_w = diffusion_algos.DiffusionNFTLoss.compute_loss(
            **{**base, "forward_prediction": pred_w},
            config=config,
            loss_mask=mask,
        )
        loss_w.backward()
        assert mask.grad is None
        torch.testing.assert_close(loss_w, loss_ref, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(pred_w.grad, pred_ref.grad, rtol=1e-6, atol=1e-6)
        for key in metrics_ref:
            assert metrics_w[key] == pytest.approx(metrics_ref[key], rel=1e-5, abs=1e-6), (mask_val, key)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fp16_and_bf16_large_latent_and_step0_stay_finite(dtype: torch.dtype):
    config = _nft_config(loss_mode="diffusion_nft", ref_kl_coef=0.2, adv_clip_max=2.0)
    gen = torch.Generator().manual_seed(67)
    shape = (2, 1024, 68)
    assert shape[1] * shape[2] > torch.finfo(torch.float16).max
    x0 = torch.randn(shape, generator=gen, dtype=torch.float32).to(dtype)
    xt = torch.randn(shape, generator=gen, dtype=torch.float32).to(dtype)
    t_expanded = torch.full((2, 1024, 1), 0.5, dtype=dtype)
    old_pred = torch.randn(shape, generator=gen, dtype=torch.float32).to(dtype)
    fwd_pred = old_pred.clone().requires_grad_(True)
    ref_pred = torch.randn(shape, generator=gen, dtype=torch.float32).to(dtype)
    reward_prob = torch.tensor([0.3, 0.7], dtype=dtype)
    mask = torch.ones((2, 1024, 1), dtype=torch.bool)
    mask[:, :16, :] = False

    loss, metrics = diffusion_algos.DiffusionNFTLoss.compute_loss(
        forward_prediction=fwd_pred,
        old_prediction=old_pred,
        ref_forward_prediction=ref_pred,
        x0=x0,
        xt=xt,
        t_expanded=t_expanded,
        reward_prob=reward_prob,
        config=config,
        loss_mask=mask,
    )
    assert torch.isfinite(loss)
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
    loss.backward()
    assert fwd_pred.grad is not None and torch.isfinite(fwd_pred.grad).all()
    torch.testing.assert_close(fwd_pred.grad[:, :16], torch.zeros_like(fwd_pred.grad[:, :16]), rtol=0.0, atol=0.0)


@pytest.mark.parametrize("shape,mask_shape", [((2, 4, 4, 4), (2, 1, 4, 4)), ((2, 3, 4, 2, 2), (2, 1, 4, 1, 1))])
def test_4d_and_5d_layouts_and_locked_t0_frame(shape: tuple[int, ...], mask_shape: tuple[int, ...]):
    config = _nft_config(loss_mode="diffusion_nft", ref_kl_coef=0.3, adv_clip_max=2.0)
    gen = torch.Generator().manual_seed(71)
    x0 = torch.randn(shape, generator=gen)
    xt = torch.randn(shape, generator=gen)
    t_expanded = torch.full(shape, 0.5)
    old_pred = torch.randn(shape, generator=gen)
    fwd_pred = (old_pred + 0.05 * torch.randn(shape, generator=gen)).detach().requires_grad_(True)
    ref_pred = torch.randn(shape, generator=gen)
    reward_prob = torch.tensor([0.25, 0.75])
    mask = torch.ones(mask_shape, dtype=torch.bool)
    if len(shape) == 4:
        mask[:, :, :1, :] = False
        xt[:, :, :1, :] = x0[:, :, :1, :]
        t_expanded[:, :, :1, :] = 0.0
    else:
        mask[:, :, :1, :, :] = False
        xt[:, :, :1, :, :] = x0[:, :, :1, :, :]
        t_expanded[:, :, :1, :, :] = 0.0

    loss, _ = diffusion_algos.DiffusionNFTLoss.compute_loss(
        forward_prediction=fwd_pred,
        old_prediction=old_pred,
        ref_forward_prediction=ref_pred,
        x0=x0,
        xt=xt,
        t_expanded=t_expanded,
        reward_prob=reward_prob,
        config=config,
        loss_mask=mask,
    )
    loss.backward()
    locked_grad = fwd_pred.grad[:, :, :1]
    torch.testing.assert_close(locked_grad, torch.zeros_like(locked_grad), rtol=0.0, atol=0.0)
    assert fwd_pred.grad[:, :, 1:].abs().sum() > 0


def test_diffusion_nft_callable_dispatch_and_omni_both_all_zero():
    nft_cfg = _nft_config(loss_mode="diffusion_nft", ref_kl_coef=0.1)
    base = _make_branch(seed=79, batch_size=2, seq_len=4, channels=3)
    mask_data = torch.tensor([[[0], [1], [1], [1]], [[1], [1], [1], [1]]], dtype=torch.bool)
    mask_out = torch.tensor([[[1], [1], [0], [0]], [[0], [1], [1], [0]]], dtype=torch.bool)
    nft_fn = diffusion_algos.get_diffusion_loss_fn("diffusion_nft")

    model_output = {k: v for k, v in base.items() if k != "reward_prob"}
    data = TensorDict({"reward_prob": base["reward_prob"], "loss_mask": mask_data}, batch_size=[2])

    res_from_data = nft_fn(config=nft_cfg, model_output={**model_output, "loss_mask": None}, data=data)
    exp_data, _ = diffusion_algos.DiffusionNFTLoss.compute_loss(**base, config=nft_cfg, loss_mask=mask_data)
    torch.testing.assert_close(res_from_data.loss, exp_data, rtol=0.0, atol=0.0)

    res_from_out = nft_fn(config=nft_cfg, model_output={**model_output, "loss_mask": mask_out}, data=data)
    exp_out, _ = diffusion_algos.DiffusionNFTLoss.compute_loss(**base, config=nft_cfg, loss_mask=mask_out)
    torch.testing.assert_close(res_from_out.loss, exp_out, rtol=0.0, atol=0.0)

    omni_cfg = _nft_config(loss_mode="omni_nft", video_ref_kl_coef=0.2, audio_ref_kl_coef=0.2)
    video = _make_branch(seed=83, batch_size=2, seq_len=4, channels=3)
    audio = _make_branch(seed=89, batch_size=2, seq_len=3, channels=3)
    v_pred = video["forward_prediction"].clone().requires_grad_(True)
    a_pred = audio["forward_prediction"].clone().requires_grad_(True)
    both_zero, both_metrics = diffusion_algos.OmniNFTLoss.compute_loss(
        video_forward_prediction=v_pred,
        video_old_prediction=video["old_prediction"],
        video_ref_forward_prediction=video["ref_forward_prediction"],
        video_x0=video["x0"],
        video_xt=video["xt"],
        video_t_expanded=video["t_expanded"],
        video_reward_prob=video["reward_prob"],
        audio_forward_prediction=a_pred,
        audio_old_prediction=audio["old_prediction"],
        audio_ref_forward_prediction=audio["ref_forward_prediction"],
        audio_x0=audio["x0"],
        audio_xt=audio["xt"],
        audio_t_expanded=audio["t_expanded"],
        audio_reward_prob=audio["reward_prob"],
        config=omni_cfg,
        video_loss_mask=torch.zeros((2, 4, 1), dtype=torch.bool),
        audio_loss_mask=torch.zeros((2, 3, 1), dtype=torch.bool),
    )
    assert both_zero.requires_grad and both_zero.item() == 0.0
    assert all(v == 0.0 for v in both_metrics.values())
    both_zero.backward()
    torch.testing.assert_close(v_pred.grad, torch.zeros_like(v_pred), rtol=0.0, atol=0.0)
    torch.testing.assert_close(a_pred.grad, torch.zeros_like(a_pred), rtol=0.0, atol=0.0)


def test_masked_ltx2_apply_x0_cfg_t0_nan_matches_active_slice():
    base = _make_branch(seed=101, batch_size=2, seq_len=5, channels=4)
    t = base["t_expanded"].clone()
    t[:, :2, :] = 0.0
    xt = base["xt"].clone()
    xt[:, :2, :] = base["x0"][:, :2, :]
    gen = torch.Generator().manual_seed(102)
    with torch.no_grad():
        old_cfg = apply_x0_cfg(xt, torch.randn(xt.shape, generator=gen), torch.randn(xt.shape, generator=gen), t, 3.0)
        ref_cfg = apply_x0_cfg(xt, torch.randn(xt.shape, generator=gen), torch.randn(xt.shape, generator=gen), t, 3.0)
    assert torch.isnan(old_cfg[:, :2]).all() and torch.isnan(ref_cfg[:, :2]).all()

    mask = torch.ones((2, 5, 1), dtype=torch.bool)
    mask[:, :2, :] = False

    nft_cfg = _nft_config(loss_mode="diffusion_nft", ref_kl_coef=0.1, adv_clip_max=2.0)
    fwd_masked = base["forward_prediction"].clone().requires_grad_(True)
    loss_masked, metrics_masked = diffusion_algos.DiffusionNFTLoss.compute_loss(
        forward_prediction=fwd_masked,
        old_prediction=old_cfg,
        ref_forward_prediction=ref_cfg,
        x0=base["x0"],
        xt=xt,
        t_expanded=t,
        reward_prob=base["reward_prob"],
        config=nft_cfg,
        loss_mask=mask,
    )
    loss_masked.backward()

    fwd_sliced = base["forward_prediction"][:, 2:].clone().requires_grad_(True)
    loss_sliced, metrics_sliced = diffusion_algos.DiffusionNFTLoss.compute_loss(
        forward_prediction=fwd_sliced,
        old_prediction=old_cfg[:, 2:],
        ref_forward_prediction=ref_cfg[:, 2:],
        x0=base["x0"][:, 2:],
        xt=xt[:, 2:],
        t_expanded=t[:, 2:],
        reward_prob=base["reward_prob"],
        config=nft_cfg,
    )
    loss_sliced.backward()

    torch.testing.assert_close(loss_masked, loss_sliced, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(fwd_masked.grad[:, 2:], fwd_sliced.grad, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(fwd_masked.grad[:, :2], torch.zeros_like(fwd_masked.grad[:, :2]), rtol=0.0, atol=0.0)
    for key in metrics_sliced:
        assert metrics_masked[key] == pytest.approx(metrics_sliced[key], rel=1e-5, abs=1e-6), key

    omni_cfg = _nft_config(loss_mode="omni_nft", video_ref_kl_coef=0.1, audio_ref_kl_coef=0.1)
    audio = _make_branch(seed=103, batch_size=2, seq_len=3, channels=4)
    v_fwd = base["forward_prediction"].clone().requires_grad_(True)
    a_fwd = audio["forward_prediction"].clone().requires_grad_(True)
    omni_loss, omni_metrics = diffusion_algos.OmniNFTLoss.compute_loss(
        video_forward_prediction=v_fwd,
        video_old_prediction=old_cfg,
        video_ref_forward_prediction=ref_cfg,
        video_x0=base["x0"],
        video_xt=xt,
        video_t_expanded=t,
        video_reward_prob=base["reward_prob"],
        audio_forward_prediction=a_fwd,
        audio_old_prediction=audio["old_prediction"],
        audio_ref_forward_prediction=audio["ref_forward_prediction"],
        audio_x0=audio["x0"],
        audio_xt=audio["xt"],
        audio_t_expanded=audio["t_expanded"],
        audio_reward_prob=audio["reward_prob"],
        config=omni_cfg,
        video_loss_mask=mask,
        audio_loss_mask=torch.ones((2, 3, 1), dtype=torch.bool),
    )
    omni_loss.backward()
    assert torch.isfinite(omni_loss)
    assert all(torch.isfinite(torch.tensor(v)) for v in omni_metrics.values())
    assert torch.isfinite(v_fwd.grad[:, 2:]).all() and torch.isfinite(a_fwd.grad).all()
    torch.testing.assert_close(v_fwd.grad[:, :2], torch.zeros_like(v_fwd.grad[:, :2]), rtol=0.0, atol=0.0)


def test_inactive_row_nan_reward_and_ref_kl_zero_masked_nan_are_isolated():
    nft_cfg = _nft_config(loss_mode="diffusion_nft", ref_kl_coef=0.5, adv_clip_max=2.0)
    base = _make_branch(seed=107, batch_size=3, seq_len=5, channels=4)
    row_mask = torch.ones((3, 5, 1), dtype=torch.bool)
    row_mask[1] = False
    keep = [0, 2]

    rp_poisoned = base["reward_prob"].clone()
    rp_poisoned[1] = float("nan")
    fwd_pad = base["forward_prediction"].clone().requires_grad_(True)
    loss_pad, metrics_pad = diffusion_algos.DiffusionNFTLoss.compute_loss(
        **{**base, "forward_prediction": fwd_pad, "reward_prob": rp_poisoned},
        config=nft_cfg,
        loss_mask=row_mask,
    )
    loss_pad.backward()

    fwd_keep = base["forward_prediction"][keep].clone().requires_grad_(True)
    loss_keep, metrics_keep = diffusion_algos.DiffusionNFTLoss.compute_loss(
        forward_prediction=fwd_keep,
        old_prediction=base["old_prediction"][keep],
        ref_forward_prediction=base["ref_forward_prediction"][keep],
        x0=base["x0"][keep],
        xt=base["xt"][keep],
        t_expanded=base["t_expanded"][keep],
        reward_prob=base["reward_prob"][keep],
        config=nft_cfg,
    )
    loss_keep.backward()

    torch.testing.assert_close(loss_pad, loss_keep, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(fwd_pad.grad[keep], fwd_keep.grad, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(fwd_pad.grad[1], torch.zeros_like(fwd_pad.grad[1]), rtol=0.0, atol=0.0)
    for key in metrics_keep:
        assert metrics_pad[key] == pytest.approx(metrics_keep[key], rel=1e-5, abs=1e-6), key

    omni_cfg = _nft_config(loss_mode="omni_nft", video_ref_kl_coef=0.5, audio_ref_kl_coef=0.5)
    audio = _make_branch(seed=109, batch_size=3, seq_len=4, channels=4)
    v_fwd = base["forward_prediction"].clone().requires_grad_(True)
    a_fwd = audio["forward_prediction"].clone().requires_grad_(True)
    omni_loss, omni_metrics = diffusion_algos.OmniNFTLoss.compute_loss(
        video_forward_prediction=v_fwd,
        video_old_prediction=base["old_prediction"],
        video_ref_forward_prediction=base["ref_forward_prediction"],
        video_x0=base["x0"],
        video_xt=base["xt"],
        video_t_expanded=base["t_expanded"],
        video_reward_prob=rp_poisoned,
        audio_forward_prediction=a_fwd,
        audio_old_prediction=audio["old_prediction"],
        audio_ref_forward_prediction=audio["ref_forward_prediction"],
        audio_x0=audio["x0"],
        audio_xt=audio["xt"],
        audio_t_expanded=audio["t_expanded"],
        audio_reward_prob=audio["reward_prob"],
        config=omni_cfg,
        video_loss_mask=row_mask,
        audio_loss_mask=torch.ones((3, 4, 1), dtype=torch.bool),
    )
    omni_loss.backward()
    assert torch.isfinite(omni_loss)
    assert omni_metrics["actor/video/reward_prob_mean"] == pytest.approx(base["reward_prob"][keep].mean().item())
    assert torch.isfinite(v_fwd.grad[keep]).all()
    torch.testing.assert_close(v_fwd.grad[1], torch.zeros_like(v_fwd.grad[1]), rtol=0.0, atol=0.0)

    zero_kl_cfg = _nft_config(loss_mode="diffusion_nft", ref_kl_coef=0.0)
    ref_nan = base["ref_forward_prediction"].clone()
    ref_nan[:, 0, :] = float("nan")
    tok_mask = torch.ones((3, 5, 1), dtype=torch.bool)
    tok_mask[:, 0, :] = False
    fwd_zkl = base["forward_prediction"].clone().requires_grad_(True)
    loss_zkl, metrics_zkl = diffusion_algos.DiffusionNFTLoss.compute_loss(
        **{**base, "forward_prediction": fwd_zkl, "ref_forward_prediction": ref_nan},
        config=zero_kl_cfg,
        loss_mask=tok_mask,
    )
    loss_zkl.backward()
    assert torch.isfinite(loss_zkl)
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics_zkl.values())
    assert torch.isfinite(fwd_zkl.grad[:, 1:]).all()
    torch.testing.assert_close(fwd_zkl.grad[:, :1], torch.zeros_like(fwd_zkl.grad[:, :1]), rtol=0.0, atol=0.0)


@pytest.mark.parametrize(
    ("dtype", "poison_field", "poison_val"),
    [
        (torch.float16, "old_and_fwd", 50000.0),
        (torch.bfloat16, "x0", 1e20),
        (torch.float32, "old_and_fwd_opposite", 3e38),
    ],
)
def test_finite_extreme_values_at_masked_tokens_do_not_overflow(
    dtype: torch.dtype,
    poison_field: str,
    poison_val: float,
):
    config = _nft_config(loss_mode="diffusion_nft", ref_kl_coef=0.2, adv_clip_max=2.0)
    raw = _make_branch(seed=113, batch_size=2, seq_len=5, channels=4)
    branch = {key: value.to(dtype) for key, value in raw.items()}
    mask = torch.ones((2, 5, 1), dtype=torch.bool)
    mask[:, 0, :] = False

    clean_fwd = branch["forward_prediction"].clone().requires_grad_(True)
    loss_clean, metrics_clean = diffusion_algos.DiffusionNFTLoss.compute_loss(
        **{**branch, "forward_prediction": clean_fwd},
        config=config,
        loss_mask=mask,
    )
    loss_clean.backward()

    poisoned = {key: value.clone() for key, value in branch.items()}
    if poison_field == "old_and_fwd":
        poisoned["old_prediction"][:, 0, :] = poison_val
        poisoned["forward_prediction"][:, 0, :] = poison_val
    elif poison_field == "x0":
        poisoned["x0"][:, 0, :] = poison_val
    else:
        poisoned["old_prediction"][:, 0, :] = -poison_val
        poisoned["forward_prediction"][:, 0, :] = poison_val
    assert all(torch.isfinite(v).all() for v in poisoned.values())

    poison_fwd = poisoned["forward_prediction"].detach().clone().requires_grad_(True)
    loss_poison, metrics_poison = diffusion_algos.DiffusionNFTLoss.compute_loss(
        **{**poisoned, "forward_prediction": poison_fwd},
        config=config,
        loss_mask=mask,
    )
    loss_poison.backward()

    torch.testing.assert_close(loss_poison, loss_clean, rtol=0.0, atol=0.0)
    torch.testing.assert_close(poison_fwd.grad[:, 1:], clean_fwd.grad[:, 1:], rtol=0.0, atol=0.0)
    torch.testing.assert_close(poison_fwd.grad[:, :1], torch.zeros_like(poison_fwd.grad[:, :1]), rtol=0.0, atol=0.0)
    assert metrics_poison == metrics_clean


def test_all_zero_microbatch_nan_and_inf_preserve_finite_zero_linear_grads():
    config = _nft_config(loss_mode="diffusion_nft", ref_kl_coef=0.5)
    base = _make_branch(seed=127, batch_size=2, seq_len=4, channels=4)
    zero_mask = torch.zeros((2, 4, 1), dtype=torch.bool)

    torch.manual_seed(128)
    linear = torch.nn.Linear(4, 4)
    finite_inp = torch.randn(2, 4, 4)
    pad_selector = torch.tensor([True, False, False, False]).view(1, 4, 1)
    fwd_from_linear = torch.where(pad_selector, torch.tensor(float("inf")), linear(finite_inp))
    fwd_from_linear = torch.where(
        torch.tensor([False, True, False, False]).view(1, 4, 1),
        torch.tensor(float("nan")),
        fwd_from_linear,
    )

    loss, metrics = diffusion_algos.DiffusionNFTLoss.compute_loss(
        **{**base, "forward_prediction": fwd_from_linear},
        config=config,
        loss_mask=zero_mask,
    )
    assert loss.requires_grad and loss.item() == 0.0
    assert all(value == 0.0 for value in metrics.values())
    loss.backward()
    assert linear.weight.grad is not None and linear.bias.grad is not None
    assert torch.isfinite(linear.weight.grad).all() and torch.isfinite(linear.bias.grad).all()
    torch.testing.assert_close(linear.weight.grad, torch.zeros_like(linear.weight.grad), rtol=0.0, atol=0.0)
    torch.testing.assert_close(linear.bias.grad, torch.zeros_like(linear.bias.grad), rtol=0.0, atol=0.0)

    leaf_fwd = base["forward_prediction"].clone()
    leaf_fwd[0, 0, 0] = float("inf")
    leaf_fwd[1, 2, 1] = float("nan")
    leaf_fwd.requires_grad_(True)
    leaf_loss, leaf_metrics = diffusion_algos.DiffusionNFTLoss.compute_loss(
        **{**base, "forward_prediction": leaf_fwd},
        config=config,
        loss_mask=zero_mask,
    )
    assert leaf_loss.requires_grad and leaf_loss.item() == 0.0
    assert all(value == 0.0 for value in leaf_metrics.values())
    leaf_loss.backward()
    assert leaf_fwd.grad is not None and torch.isfinite(leaf_fwd.grad).all()
    torch.testing.assert_close(leaf_fwd.grad, torch.zeros_like(leaf_fwd), rtol=0.0, atol=0.0)


def test_weighted_mask_scale_invariance_across_extreme_fp32_bf16_and_fp64_ranges():
    cfg_small = _nft_config(loss_mode="diffusion_nft", ref_kl_coef=0.0, adv_clip_max=5.0, mix_beta=0.1)
    base = _make_branch(seed=131, batch_size=2, seq_len=6, channels=4)

    unit_mask = torch.zeros((2, 6, 4), dtype=torch.float32)
    unit_mask[:, 0, 0] = 1.0
    fwd_unit = base["forward_prediction"].clone().requires_grad_(True)
    loss_unit, metrics_unit = diffusion_algos.DiffusionNFTLoss.compute_loss(
        **{**base, "forward_prediction": fwd_unit},
        config=cfg_small,
        loss_mask=unit_mask,
    )
    loss_unit.backward()

    for dtype, val in ((torch.float32, 2.0e-38), (torch.float32, 1.2e-38), (torch.bfloat16, 1.2e-38)):
        scaled_mask = torch.zeros((2, 6, 4), dtype=dtype)
        scaled_mask[:, 0, 0] = val
        fwd = base["forward_prediction"].clone().requires_grad_(True)
        loss, metrics = diffusion_algos.DiffusionNFTLoss.compute_loss(
            **{**base, "forward_prediction": fwd},
            config=cfg_small,
            loss_mask=scaled_mask,
        )
        loss.backward()
        torch.testing.assert_close(loss, loss_unit, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(fwd.grad, fwd_unit.grad, rtol=1e-6, atol=1e-6)
        for key in metrics_unit:
            assert metrics[key] == pytest.approx(metrics_unit[key], rel=1e-5, abs=1e-6), (dtype, val, key)

    omni_small = _nft_config(loss_mode="omni_nft", adv_clip_max=5.0, mix_beta=0.1)
    audio = _make_branch(seed=133, batch_size=2, seq_len=6, channels=4)
    v_unit = base["forward_prediction"].clone().requires_grad_(True)
    a_unit = audio["forward_prediction"].clone().requires_grad_(True)
    omni_unit_loss, _ = diffusion_algos.OmniNFTLoss.compute_loss(
        video_forward_prediction=v_unit,
        video_old_prediction=base["old_prediction"],
        video_ref_forward_prediction=base["ref_forward_prediction"],
        video_x0=base["x0"],
        video_xt=base["xt"],
        video_t_expanded=base["t_expanded"],
        video_reward_prob=base["reward_prob"],
        audio_forward_prediction=a_unit,
        audio_old_prediction=audio["old_prediction"],
        audio_ref_forward_prediction=audio["ref_forward_prediction"],
        audio_x0=audio["x0"],
        audio_xt=audio["xt"],
        audio_t_expanded=audio["t_expanded"],
        audio_reward_prob=audio["reward_prob"],
        config=omni_small,
        video_loss_mask=unit_mask,
        audio_loss_mask=torch.ones((2, 6, 1), dtype=torch.bool),
    )
    omni_unit_loss.backward()

    v_small = base["forward_prediction"].clone().requires_grad_(True)
    a_small = audio["forward_prediction"].clone().requires_grad_(True)
    small_vm = torch.zeros((2, 6, 4), dtype=torch.float32)
    small_vm[:, 0, 0] = 1.2e-38
    omni_small_loss, _ = diffusion_algos.OmniNFTLoss.compute_loss(
        video_forward_prediction=v_small,
        video_old_prediction=base["old_prediction"],
        video_ref_forward_prediction=base["ref_forward_prediction"],
        video_x0=base["x0"],
        video_xt=base["xt"],
        video_t_expanded=base["t_expanded"],
        video_reward_prob=base["reward_prob"],
        audio_forward_prediction=a_small,
        audio_old_prediction=audio["old_prediction"],
        audio_ref_forward_prediction=audio["ref_forward_prediction"],
        audio_x0=audio["x0"],
        audio_xt=audio["xt"],
        audio_t_expanded=audio["t_expanded"],
        audio_reward_prob=audio["reward_prob"],
        config=omni_small,
        video_loss_mask=small_vm,
        audio_loss_mask=torch.ones((2, 6, 1), dtype=torch.bool),
    )
    omni_small_loss.backward()
    torch.testing.assert_close(omni_small_loss, omni_unit_loss, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(v_small.grad, v_unit.grad, rtol=1e-6, atol=1e-6)

    cfg_std = _nft_config(loss_mode="diffusion_nft", ref_kl_coef=0.5, adv_clip_max=2.0)
    big = _make_branch(seed=137, batch_size=2, seq_len=1024, channels=68)
    loss_big_ref, _ = diffusion_algos.DiffusionNFTLoss.compute_loss(**big, config=cfg_std)
    loss_big, _ = diffusion_algos.DiffusionNFTLoss.compute_loss(
        **big,
        config=cfg_std,
        loss_mask=torch.full((2, 1024, 1), 1e34, dtype=torch.float32),
    )
    torch.testing.assert_close(loss_big, loss_big_ref, rtol=1e-5, atol=1e-5)

    base_weights = torch.tensor(
        [[[0.0], [1.0], [3.0], [7.0], [0.0], [2.0]], [[2.0], [0.0], [5.0], [1.0], [4.0], [0.0]]],
        dtype=torch.float64,
    )
    fwd_wref = base["forward_prediction"].clone().requires_grad_(True)
    loss_wref, metrics_wref = diffusion_algos.DiffusionNFTLoss.compute_loss(
        **{**base, "forward_prediction": fwd_wref},
        config=cfg_std,
        loss_mask=base_weights,
    )
    loss_wref.backward()

    for scale in (1e-50, 1e40):
        fwd_s = base["forward_prediction"].clone().requires_grad_(True)
        l_s, m_s = diffusion_algos.DiffusionNFTLoss.compute_loss(
            **{**base, "forward_prediction": fwd_s},
            config=cfg_std,
            loss_mask=base_weights * scale,
        )
        l_s.backward()
        torch.testing.assert_close(l_s, loss_wref, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(fwd_s.grad, fwd_wref.grad, rtol=1e-6, atol=1e-6)
        for key in metrics_wref:
            assert m_s[key] == pytest.approx(metrics_wref[key], rel=1e-5, abs=1e-6), (scale, key)

    fwd_ref_u = base["forward_prediction"].clone().requires_grad_(True)
    l_ref_u, _ = diffusion_algos.DiffusionNFTLoss.compute_loss(
        **{**base, "forward_prediction": fwd_ref_u}, config=cfg_std
    )
    l_ref_u.backward()
    fwd_huge = base["forward_prediction"].clone().requires_grad_(True)
    l_huge, _ = diffusion_algos.DiffusionNFTLoss.compute_loss(
        **{**base, "forward_prediction": fwd_huge},
        config=cfg_std,
        loss_mask=torch.full((2, 6, 4), 1e308, dtype=torch.float64),
    )
    l_huge.backward()
    torch.testing.assert_close(l_huge, l_ref_u, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(fwd_huge.grad, fwd_ref_u.grad, rtol=1e-6, atol=1e-6)


def test_fp64_input_dtype_promotion_matches_unmasked_on_active_and_all_zero_paths():
    cfg = _nft_config(loss_mode="diffusion_nft", ref_kl_coef=0.0, adv_clip_max=2.0)
    ones_mask = torch.ones((2, 4, 1), dtype=torch.bool)
    zero_mask = torch.zeros((2, 4, 1), dtype=torch.bool)

    x0_64 = torch.full((2, 4, 3), 1.0 + 1e-8, dtype=torch.float64)
    xt_32 = torch.ones((2, 4, 3), dtype=torch.float32)
    t_32 = torch.full((2, 4, 1), 0.5, dtype=torch.float32)
    zeros_32 = torch.zeros((2, 4, 3), dtype=torch.float32)
    rp_32 = torch.tensor([0.3, 0.7], dtype=torch.float32)

    fwd_unmasked = zeros_32.clone().requires_grad_(True)
    loss_unmasked, _ = diffusion_algos.DiffusionNFTLoss.compute_loss(
        forward_prediction=fwd_unmasked,
        old_prediction=zeros_32,
        ref_forward_prediction=zeros_32,
        x0=x0_64,
        xt=xt_32,
        t_expanded=t_32,
        reward_prob=rp_32,
        config=cfg,
    )
    loss_unmasked.backward()

    fwd_ones = zeros_32.clone().requires_grad_(True)
    loss_ones, _ = diffusion_algos.DiffusionNFTLoss.compute_loss(
        forward_prediction=fwd_ones,
        old_prediction=zeros_32,
        ref_forward_prediction=zeros_32,
        x0=x0_64,
        xt=xt_32,
        t_expanded=t_32,
        reward_prob=rp_32,
        config=cfg,
        loss_mask=ones_mask,
    )
    loss_ones.backward()

    loss_zero, _ = diffusion_algos.DiffusionNFTLoss.compute_loss(
        forward_prediction=zeros_32.clone().requires_grad_(True),
        old_prediction=zeros_32,
        ref_forward_prediction=zeros_32,
        x0=x0_64,
        xt=xt_32,
        t_expanded=t_32,
        reward_prob=rp_32,
        config=cfg,
        loss_mask=zero_mask,
    )

    assert loss_unmasked.dtype == loss_ones.dtype == loss_zero.dtype == torch.float64
    assert loss_ones.item() > 0.0
    torch.testing.assert_close(loss_ones, loss_unmasked, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(fwd_ones.grad, fwd_unmasked.grad, rtol=1e-6, atol=1e-6)

    gen = torch.Generator().manual_seed(139)
    x0_32 = torch.randn((2, 4, 3), generator=gen, dtype=torch.float32)
    xt_32b = torch.randn((2, 4, 3), generator=gen, dtype=torch.float32)
    t_64 = torch.full((2, 4, 1), 0.5, dtype=torch.float64)
    loss_t64_ref, _ = diffusion_algos.DiffusionNFTLoss.compute_loss(
        forward_prediction=zeros_32.clone().requires_grad_(True),
        old_prediction=zeros_32,
        ref_forward_prediction=zeros_32,
        x0=x0_32,
        xt=xt_32b,
        t_expanded=t_64,
        reward_prob=rp_32,
        config=cfg,
    )
    loss_t64_ones, _ = diffusion_algos.DiffusionNFTLoss.compute_loss(
        forward_prediction=zeros_32.clone().requires_grad_(True),
        old_prediction=zeros_32,
        ref_forward_prediction=zeros_32,
        x0=x0_32,
        xt=xt_32b,
        t_expanded=t_64,
        reward_prob=rp_32,
        config=cfg,
        loss_mask=ones_mask,
    )
    loss_t64_zero, _ = diffusion_algos.DiffusionNFTLoss.compute_loss(
        forward_prediction=zeros_32.clone().requires_grad_(True),
        old_prediction=zeros_32,
        ref_forward_prediction=zeros_32,
        x0=x0_32,
        xt=xt_32b,
        t_expanded=t_64,
        reward_prob=rp_32,
        config=cfg,
        loss_mask=zero_mask,
    )
    assert loss_t64_ref.dtype == loss_t64_ones.dtype == loss_t64_zero.dtype == torch.float64
    torch.testing.assert_close(loss_t64_ones, loss_t64_ref, rtol=1e-12, atol=1e-12)


def test_1d_batch_masked_loss_matches_2d_singleton_and_isolates_inactive_row():
    cfg = _nft_config(loss_mode="diffusion_nft", ref_kl_coef=0.3, adv_clip_max=2.0)
    x0 = torch.tensor([1.0, 2.0, 3.0])
    xt = torch.tensor([1.5, 2.5, 3.5])
    t = torch.tensor([0.5, 0.5, 0.5])
    old = torch.tensor([0.1, 0.2, 0.3])
    ref = torch.tensor([0.0, -0.1, 0.2])
    rp = torch.tensor([0.2, float("nan"), 0.8])
    mask = torch.tensor([True, False, True])

    fwd_1d = torch.tensor([0.2, float("nan"), 0.4], requires_grad=True)
    loss_1d, metrics_1d = diffusion_algos.DiffusionNFTLoss.compute_loss(
        forward_prediction=fwd_1d,
        old_prediction=old,
        ref_forward_prediction=ref,
        x0=x0,
        xt=xt,
        t_expanded=t,
        reward_prob=rp,
        config=cfg,
        loss_mask=mask,
    )
    loss_1d.backward()

    fwd_2d = fwd_1d.detach().unsqueeze(1).clone().requires_grad_(True)
    loss_2d, metrics_2d = diffusion_algos.DiffusionNFTLoss.compute_loss(
        forward_prediction=fwd_2d,
        old_prediction=old.unsqueeze(1),
        ref_forward_prediction=ref.unsqueeze(1),
        x0=x0.unsqueeze(1),
        xt=xt.unsqueeze(1),
        t_expanded=t.unsqueeze(1),
        reward_prob=rp,
        config=cfg,
        loss_mask=mask.unsqueeze(1),
    )
    loss_2d.backward()

    torch.testing.assert_close(loss_1d, loss_2d, rtol=0.0, atol=0.0)
    torch.testing.assert_close(fwd_1d.grad, fwd_2d.grad.squeeze(1), rtol=0.0, atol=0.0)
    assert fwd_1d.grad[1].item() == 0.0
    assert torch.isfinite(fwd_1d.grad).all() and fwd_1d.grad[[0, 2]].abs().sum() > 0
    assert metrics_1d == metrics_2d


@pytest.mark.parametrize(
    "mask_dtype",
    [torch.uint16, torch.uint32, torch.uint64, torch.float8_e4m3fn, torch.float8_e5m2],
)
def test_uint_and_float8_masks_are_validated_and_match_bool_mask(mask_dtype: torch.dtype):
    cfg = _nft_config(loss_mode="diffusion_nft", ref_kl_coef=0.2, adv_clip_max=2.0)
    base = _make_branch(seed=149, batch_size=2, seq_len=4, channels=3)
    bool_mask = torch.tensor([[[False], [True], [True], [False]], [[True], [True], [False], [True]]])
    typed_mask = bool_mask.to(torch.float32).to(mask_dtype)

    fwd_ref = base["forward_prediction"].clone().requires_grad_(True)
    loss_ref, metrics_ref = diffusion_algos.DiffusionNFTLoss.compute_loss(
        **{**base, "forward_prediction": fwd_ref},
        config=cfg,
        loss_mask=bool_mask,
    )
    loss_ref.backward()

    fwd_typed = base["forward_prediction"].clone().requires_grad_(True)
    loss_typed, metrics_typed = diffusion_algos.DiffusionNFTLoss.compute_loss(
        **{**base, "forward_prediction": fwd_typed},
        config=cfg,
        loss_mask=typed_mask,
    )
    loss_typed.backward()

    torch.testing.assert_close(loss_typed, loss_ref, rtol=0.0, atol=0.0)
    torch.testing.assert_close(fwd_typed.grad, fwd_ref.grad, rtol=0.0, atol=0.0)
    assert metrics_typed == metrics_ref


@pytest.mark.parametrize(
    ("mask_dtype", "bad_value", "match"),
    [
        (torch.float8_e4m3fn, -1.0, "non-negative"),
        (torch.float8_e4m3fn, float("nan"), "finite"),
        (torch.float8_e5m2, -1.0, "non-negative"),
        (torch.float8_e5m2, float("inf"), "finite"),
    ],
)
def test_invalid_float8_masks_raise_value_error(mask_dtype: torch.dtype, bad_value: float, match: str):
    cfg = _nft_config(loss_mode="diffusion_nft")
    base = _make_branch(seed=151, batch_size=2, seq_len=4, channels=3)
    mask = torch.ones((2, 4, 1), dtype=torch.float32)
    mask[0, 0, 0] = bad_value
    with pytest.raises(ValueError, match=match):
        diffusion_algos.DiffusionNFTLoss.compute_loss(**base, config=cfg, loss_mask=mask.to(mask_dtype))
