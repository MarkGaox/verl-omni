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
"""CPU unit tests for optional token/element loss masks on DiffusionNFTLoss and OmniNFTLoss."""

import pytest
import torch
from tensordict import TensorDict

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
    """Masking locked prefix tokens matches slicing them out before DiffusionNFTLoss."""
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
    """Frame-0 locked tokens in OmniNFT video branch get zero gradient and exact sliced loss."""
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
    """Rows with denom_1d == 0 produce exact zero gradient and do not dilute active row averages."""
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
    """All-zero masks keep predictions attached to autograd with exact finite zero gradients."""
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
    """All-ones and uniform small-sum weighted masks (0 < denom < 1) match unmasked loss and metrics."""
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
    """Large FP16/BF16 latents (> 65504 elements) and step-0 v==v_old never overflow or produce NaN/Inf."""
    config = _nft_config(loss_mode="diffusion_nft", ref_kl_coef=0.2, adv_clip_max=2.0)
    gen = torch.Generator().manual_seed(67)
    shape = (2, 1024, 68)  # 69,632 elements per sample (> float16 max 65,504)
    x0 = torch.randn(shape, generator=gen, dtype=torch.float32).to(dtype)
    xt = torch.randn(shape, generator=gen, dtype=torch.float32).to(dtype)
    t_expanded = torch.full((2, 1024, 1), 0.5, dtype=dtype)
    old_pred = torch.randn(shape, generator=gen, dtype=torch.float32).to(dtype)
    # Step-0 regime: forward_prediction == old_prediction -> contraction_scale == 0.0.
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
    """4D/5D latent masks with locked t=0 frame keep zero gradient on locked tokens and match active slice."""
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
    """DiffusionNFTLoss.__call__ resolves mask (model_output > data); OmniNFT handles both modalities all-zero."""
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
