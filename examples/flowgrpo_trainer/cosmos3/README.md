# Train Cosmos3 with FlowGRPO (V1 Sync Trainer)

Last updated: 12/27/2026

Online LoRA FlowGRPO recipes for NVIDIA Cosmos3 visual world models covering
Text-to-Image (T2I) and first-frame Image-to-Video (I2V) through the shared
`verl_omni/pipelines/cosmos3_flow_grpo/` adapter package.

> **Checkpoint license notice:** Hugging Face Cosmos3 checkpoints are governed
> by NVIDIA's model license terms rather than `verl-omni`'s Apache-2.0 license.
> Review and accept the applicable model license terms before downloading weights.

## Support Matrix

| Checkpoint | Params | T2I | First-Frame I2V | Status |
| --- | ---: | --- | --- | --- |
| `nvidia/Cosmos3-Edge` | 4B | `512x512`, `shift=3.0`, `sde` | `480x832`, `shift=12.0`, `cps` | T2I & First-Frame I2V converged (4x B200: 120-step T2I, 60-step I2V) |
| `nvidia/Cosmos3-Nano` | 16B | `1024x1024`, `shift=3.0`, `sde` | `480x832` (`720x1280` parity verified), `shift=10.0`, `cps` | T2I & First-Frame I2V converged (4x B200: 80-step T2I, 60-step I2V) |
| `nvidia/Cosmos3-Super-Text2Image` | 64B | `1024x1024`, `shift=3.0`, `sde`, `CFG=4.0` | Unsupported (rejected) | T2I converged (4x B200: 50-step PickScore; OCR `TP=4` gate `0.9005` & 64B save/restore verified) |
| `nvidia/Cosmos3-Super` | 64B | `1024x1024`, `shift=3.0`, `sde`, `CFG=5.0` | `480x832` & `720x1280`, `shift=10.0`, `cps` | T2I & I2V (480p `TP=2`, 720p `TP=4`) parity verified on 4x B200 |
| `nvidia/Cosmos3-Super-Image2Video` | 64B | Unsupported (rejected) | `480x832`, `base_fps=16`, `shift=5.0`, `cps` | First-Frame I2V converged (4x B200: 40-step VideoAlign, `base_fps=16` @ 24 fps) |

Distilled `4Step` checkpoints and quantized `*-FP8` variants are intentionally
rejected at capability-inspection time.

## Data Preparation

### T2I (Pick-a-Pic v1 SFW / Flow-GRPO text splits)

```bash
export WORKSPACE="${WORKSPACE:-$HOME}"
python3 examples/flowgrpo_trainer/data_process/cosmos3_t2i.py \
    --output-dir "$WORKSPACE/data/pickapic_v1/cosmos3_t2i" \
    --train-size 4096 \
    --validation-size 128
```

To use local `train.txt` and `test.txt` prompt files instead of the Hugging Face
Pick-a-Pic dataset, pass `--input-dir /path/to/prompts`. Pass `--ocr` to extract
double-quoted target text into `reward_model.ground_truth` (`ability="ocr"`,
default `data_source="flow_grpo/ocr"`, default `--output-dir`
`~/data/ocr/cosmos3_t2i`) for `genrm_ocr` evaluation.

### First-Frame I2V (JSONL with condition images)

Each JSONL line provides `prompt` and `image` (path relative to `--input-dir`).
Negative prompts stay text-only (no `<image>` placeholder).

```bash
export WORKSPACE="${WORKSPACE:-$HOME}"
python3 examples/flowgrpo_trainer/data_process/cosmos3_i2v.py \
    --input-dir "$WORKSPACE/data/cosmos3_i2v_raw" \
    --output-dir "$WORKSPACE/data/cosmos3_i2v"
```

## Launch

### Cosmos3-Edge (4B) T2I with PickScore

Default launcher settings match the verified 120-step 4x B200 convergence run
(`512x512`, `batch=8`, `n=16`, `lora_rank=64`, `lora_alpha=64`, `lora_dtype=float32`,
`global_std=False`, `kl_loss_coef=0.01`):

```bash
MODEL_PATH=/path/to/Cosmos3-Edge \
    bash examples/flowgrpo_trainer/cosmos3/run_cosmos3_edge_t2i_pickscore_lora_v1.sh
```

For single-GPU (`1x 80 GB`) runs, enable FSDP offloading:

```bash
NUM_GPUS=1 PARAM_OFFLOAD=True OPTIMIZER_OFFLOAD=True \
MODEL_PATH=/path/to/Cosmos3-Edge \
    bash examples/flowgrpo_trainer/cosmos3/run_cosmos3_edge_t2i_pickscore_lora_v1.sh
```

### Cosmos3-Edge (4B) First-Frame I2V with VideoAlign

Default launcher settings match the verified 60-step 4x B200 convergence run
(`480x832`, 25 frames @ 24 fps, `batch=8`, `n=12`, `lora_rank=64`, `lora_alpha=128`,
`lora_dtype=float32`, `global_std=True`, cosine `lr=8e-5`, `kl_loss_coef=0.0008`,
`sde_type=cps`, contiguous `sde_window_range="[2,10]"`). Download
`KlingTeam/VideoReward` (providing `checkpoint-11352/model.pth`) and
`Qwen/Qwen2-VL-2B-Instruct`, then run:

```bash
MODEL_PATH=/path/to/Cosmos3-Edge \
VIDEOALIGN_MODEL_PATH=/path/to/VideoReward/checkpoint-11352/model.pth \
VIDEOALIGN_BASE_MODEL_PATH=/path/to/Qwen2-VL-2B-Instruct \
    bash examples/flowgrpo_trainer/cosmos3/run_cosmos3_edge_i2v_videoalign_lora_v1.sh
```

On 180 GB B200 GPUs you may pass `ENABLE_GRADIENT_CHECKPOINTING=False` (`34.23 GiB`
peak VRAM per GPU). On a single 80 GB GPU, pass `NUM_GPUS=1 VIDEOALIGN_DEVICES=[0]
PARAM_OFFLOAD=True OPTIMIZER_OFFLOAD=True`.

### Cosmos3-Nano (16B) T2I with PickScore

Default launcher settings match the verified 80-step 4x B200 convergence run
(`1024x1024`, `batch=8`, `n=16`, `lora_rank=64`, `lora_alpha=128`,
`lora_dtype=float32`, cosine `lr=2e-4`, `min_lr_ratio=0.25`, `kl_loss_coef=0.002`,
`global_std=False`, `FSDP_SIZE=1`, `ENABLE_GRADIENT_CHECKPOINTING=False`, 4-GPU
PickScore):

```bash
MODEL_PATH=/path/to/Cosmos3-Nano \
    bash examples/flowgrpo_trainer/cosmos3/run_cosmos3_nano_t2i_pickscore_lora_v1.sh
```

On 4x 80 GB GPUs, enable FSDP sharding and gradient checkpointing (`~47.7 GiB`
steady-state VRAM):

```bash
FSDP_SIZE=4 RESHARD_AFTER_FORWARD=True ENABLE_GRADIENT_CHECKPOINTING=True \
MODEL_PATH=/path/to/Cosmos3-Nano \
    bash examples/flowgrpo_trainer/cosmos3/run_cosmos3_nano_t2i_pickscore_lora_v1.sh
```

### Cosmos3-Nano (16B) First-Frame I2V with VideoAlign

Default launcher settings match the verified 60-step 4x B200 convergence run
(`480x832`, 25 frames @ 24 fps, `video_flow_shift=10.0`, `batch=8`, `n=12`,
`lora_rank=64`, `lora_alpha=64`, `lora_dtype=float32`, `global_std=False`,
cosine `lr=1e-4`, `min_lr_ratio=0.2`, `kl_loss_coef=0.0005`, `sde_type=cps`,
`sde_window_range="[2,9]"`, `sde_contiguous=False`):

```bash
MODEL_PATH=/path/to/Cosmos3-Nano \
VIDEOALIGN_MODEL_PATH=/path/to/VideoReward/checkpoint-11352/model.pth \
VIDEOALIGN_BASE_MODEL_PATH=/path/to/Qwen2-VL-2B-Instruct \
    bash examples/flowgrpo_trainer/cosmos3/run_cosmos3_nano_i2v_videoalign_lora_v1.sh
```

Override `HEIGHT=720 WIDTH=1280` for 720p (snapped to `736x1280`; parity verified
at `58.01 GiB` under `FSDP_SIZE=4`), or pass `FSDP_SIZE=4 RESHARD_AFTER_FORWARD=True
PARAM_OFFLOAD=True OPTIMIZER_OFFLOAD=True` on 80 GB GPUs. Keep `sde_window_range="[2,9]"`
with `video_flow_shift=10.0` so late-step small `std_dev_t` does not create a KL floor.

### Cosmos3-Super (64B) T2I with PickScore (`Super-Text2Image` & `Super`)

Default launcher settings match the verified 50-step 4x B200 convergence run on
`nvidia/Cosmos3-Super-Text2Image` (`1024x1024`, `ROLLOUT_TP=2`, `FSDP_SIZE=4`,
`RESHARD_AFTER_FORWARD=True`, `ENABLE_GRADIENT_CHECKPOINTING=False`, `batch=8`,
`n=16`, `guidance_scale=4.0`, `lora_rank=64`, `lora_alpha=128`, `lora_dtype=float32`,
cosine `lr=2e-4`, `min_lr_ratio=0.25`, `weight_decay=1e-3`, `eps=1e-9`,
`kl_loss_coef=0.002`, `global_std=False`):

```bash
MODEL_PATH=/path/to/Cosmos3-Super-Text2Image \
    bash examples/flowgrpo_trainer/cosmos3/run_cosmos3_super_t2i_pickscore_lora_v1.sh
```

For `nvidia/Cosmos3-Super` T2I, override `MODEL_PATH=/path/to/Cosmos3-Super
GUIDANCE_SCALE=5.0`. On 4-8x 80 GB GPUs, pass `ROLLOUT_TP=4
ENABLE_GRADIENT_CHECKPOINTING=True PARAM_OFFLOAD=True OPTIMIZER_OFFLOAD=True`.

### Cosmos3-Super (64B) First-Frame I2V with VideoAlign (`Super-Image2Video` & `Super`)

Default launcher settings match the verified 40-step 4x B200 convergence run on
`nvidia/Cosmos3-Super-Image2Video` (`480x832`, 25 frames @ 24 fps with
`base_fps=16.0` mRoPE scaling, `video_flow_shift=5.0`, `ROLLOUT_TP=2`,
`FSDP_SIZE=4`, `RESHARD_AFTER_FORWARD=True`, `ENABLE_GRADIENT_CHECKPOINTING=True`,
`batch=4`, `n=12`, `lora_rank=64`, `lora_alpha=128`, `lora_dtype=float32`,
cosine `lr=1.5e-4`, `min_lr_ratio=0.2`, `weight_decay=1e-3`, `eps=1e-9`,
`kl_loss_coef=0.0005`, `sde_type=cps`, `sde_window_range="[2,9]"`):

```bash
MODEL_PATH=/path/to/Cosmos3-Super-Image2Video \
VIDEOALIGN_MODEL_PATH=/path/to/VideoReward/checkpoint-11352/model.pth \
VIDEOALIGN_BASE_MODEL_PATH=/path/to/Qwen2-VL-2B-Instruct \
    bash examples/flowgrpo_trainer/cosmos3/run_cosmos3_super_i2v_videoalign_lora_v1.sh
```

For `nvidia/Cosmos3-Super` I2V, override `MODEL_PATH=/path/to/Cosmos3-Super
VIDEO_FLOW_SHIFT=10.0` (and add `HEIGHT=720 WIDTH=1280 ROLLOUT_TP=4` for 720p,
parity-verified at `86.66 GiB`/GPU).

## Cosmos3-Edge (4B) Convergence & Qualitative Results

### T2I PickScore Convergence (4× NVIDIA B200 180 GB, 120 steps / 15,360 images)

Verified with `run_cosmos3_edge_t2i_pickscore_lora_v1.sh` defaults on
`CarperAI/pickapic_v1_no_images_training_sfw` (`4,096` train / `32` held-out val
prompts, 20-step deterministic ODE): held-out Val PickScore climbed monotonically
from **`0.71619 → 0.73579`** (`+0.01960` mean / `+0.03005` median, `22/32` wins)
with mean `rollout_corr/logprob_abs_diff_mean = 1.16e-4`, `0/120` nonfinite grad
steps, `71.55 s/step`, and `19.40 GiB` peak VRAM/GPU.

![Cosmos3-Edge 4B T2I PickScore convergence metrics on 4x B200](https://gist.githubusercontent.com/MarkGaox/520daf17aab75895358008d643676584/raw/0f3f8f6cbce7dece2145f12410bdc6c6a0a7933e/cosmos3_edge_b200_convergence.png)

![Cosmos3-Edge 4B T2I held-out Before vs After visual grid](https://gist.githubusercontent.com/MarkGaox/520daf17aab75895358008d643676584/raw/0f3f8f6cbce7dece2145f12410bdc6c6a0a7933e/cosmos3_edge_b200_val_grid.jpg)

### First-Frame I2V VideoAlign Convergence (4× NVIDIA B200 180 GB, 60 steps / 5,760 clips)

Verified with `run_cosmos3_edge_i2v_videoalign_lora_v1.sh` defaults
(`ENABLE_GRADIENT_CHECKPOINTING=False`) on an image-disjoint VBench-I2V split
(`436` train / `24` unseen val pairs, 20-step deterministic ODE): held-out Val
VideoAlign climbed from **`+0.92570 → +0.96891`** (`+0.04321` mean / `+0.08001`
median, `15/24` wins) with `+2.4%` richer Farneback optical flow, unchanged
`19.94 dB` Frame-0 PSNR, mean `rollout_corr/logprob_abs_diff_mean = 6.3e-5`,
`0/60` nonfinite grad steps, `137.18 s/step`, and `34.23 GiB` peak VRAM/GPU.

![Cosmos3-Edge 4B First-Frame I2V VideoAlign convergence metrics on 4x B200](https://gist.githubusercontent.com/MarkGaox/520daf17aab75895358008d643676584/raw/0f3f8f6cbce7dece2145f12410bdc6c6a0a7933e/cosmos3_edge_b200_i2v_convergence.png)

![Cosmos3-Edge 4B First-Frame I2V held-out Before vs After keyframe filmstrip](https://gist.githubusercontent.com/MarkGaox/520daf17aab75895358008d643676584/raw/0f3f8f6cbce7dece2145f12410bdc6c6a0a7933e/cosmos3_edge_b200_i2v_filmstrip.jpg)

Single-GPU `1× H100 80 GB` rollout-vs-actor parity (`native`/`TORCH_SDPA` and
`FA3`, `logprob_abs_diff <= 2.0e-4`) and a 2-step I2V VideoAlign sanity run
(`logprob_abs_diff = 1.86e-5`, `0` nonfinite grads) were also verified prior to
the 4× B200 convergence runs.

## Cosmos3-Nano (16B) Convergence & Qualitative Results

### T2I PickScore Convergence (`1024x1024`, 4× NVIDIA B200 180 GB, 80 steps / 10,240 images)

Verified with `run_cosmos3_nano_t2i_pickscore_lora_v1.sh` defaults on the
identical `CarperAI/pickapic_v1_no_images_training_sfw` split (`4,096` train /
`32` held-out val prompts, 20-step deterministic ODE): held-out Val PickScore
climbed from **`0.79043 → 0.80148`** (`+0.01105`, `21/32` wins; surpasses
35-step Native UniPC Karras `0.79604` vs. `0.79110` on identical JPEG re-scoring)
with mean `rollout_corr/logprob_abs_diff_mean = 3.53e-4`, `0/80` nonfinite grad
steps, `101.51 s/step` (`1.49×` faster than `FSDP_SIZE=4`), and `79.06 GiB` peak
VRAM/GPU.

![Cosmos3-Nano 16B T2I 1024x1024 PickScore convergence metrics on 4x B200](https://github.com/user-attachments/assets/1686895a-6ced-4638-8c23-7536e30099a4)

![Cosmos3-Nano 16B T2I 1024x1024 held-out Before vs After visual grid](https://github.com/user-attachments/assets/41e62c2c-dd3f-4b46-83e4-e3f803c81dcb)

### First-Frame I2V VideoAlign Convergence (`480x832`, 25f, 4× NVIDIA B200 180 GB, 60 steps / 5,760 clips)

Verified with `run_cosmos3_nano_i2v_videoalign_lora_v1.sh` defaults on the
identical image-disjoint VBench-I2V split (`436` train / `24` unseen val pairs,
20-step deterministic ODE): held-out Val VideoAlign climbed from
**`+0.97495 → +1.00327`** peak at step 40 (`+0.02832`, `14/24` wins) and
**`+0.98643`** at step 60 (`+0.01148`) with `+17.0%` richer Farneback optical
flow, `+0.033` offline H.264 `MQ_z`, unchanged `19.93 dB` Frame-0 PSNR, mean
`rollout_corr/logprob_abs_diff_mean = 1.46e-4`, `0/60` nonfinite grad steps,
`211.45 s/step`, and `75.11 GiB` peak VRAM/GPU.

![Cosmos3-Nano 16B First-Frame I2V VideoAlign convergence metrics on 4x B200](https://github.com/user-attachments/assets/2c1ac075-a0e9-4a1e-891f-158aa6aabc60)

![Cosmos3-Nano 16B First-Frame I2V held-out Before vs After keyframe filmstrip](https://github.com/user-attachments/assets/c0bf00b1-a5cf-45f3-8648-1c2ef66ba7ec)

Pre-training qualification gates on `nvidia/Cosmos3-Nano@2cb71cf6eccc` also
verified `0` missing/unexpected keys, exact `144` generation-only LoRA modules
(`0` leakage to unused `lm_head` / `action_proj_*` / `audio_proj_*`), zero-update
parity on `1024x1024` T2I and `720x1280` I2V (`logprob_abs_diff <= 2.43e-4`,
`58.01 GiB` @ `FSDP_SIZE=4`), and bit-exact LoRA weight sync and checkpoint
save/restore.

## Cosmos3-Super (64B) Convergence & Qualitative Results

### T2I PickScore Convergence (`1024x1024`, 4× NVIDIA B200 180 GB, 50 steps / 6,400 images)

Verified with `run_cosmos3_super_t2i_pickscore_lora_v1.sh` defaults on
`nvidia/Cosmos3-Super-Text2Image@67f2635037e7` and the identical
`CarperAI/pickapic_v1_no_images_training_sfw` split (`4,096` train / `32` held-out
val prompts, 20-step deterministic ODE): held-out Val PickScore climbed from
**`0.85077 → 0.85417`** (`+0.00340`, `20/32` wins, peak at step 50; `+0.00410`
over the `N=8, eps=1e-8, wd=1e-2` ablation at step 30; closes `88%` of the
20→35-step Native UniPC Karras gap `0.84475 → 0.84790` vs. `0.84835` on matched
JPEGs) with mean `rollout_corr/logprob_abs_diff_mean = 8.8e-5` (max `1.52e-4`),
`0/50` nonfinite grad steps, bounded 256-module `s_max` (median `0.511`),
`331.0 s/step`, and `105.08 GiB` peak VRAM/GPU.

### First-Frame I2V VideoAlign Convergence (`480x832`, 25f, `base_fps=16.0`, 4× NVIDIA B200, 40 steps / 1,920 clips)

Verified with `run_cosmos3_super_i2v_videoalign_lora_v1.sh` defaults on
`nvidia/Cosmos3-Super-Image2Video@aff3063f8684` (`base_fps=16.0` @ 24 fps,
`video_flow_shift=5.0`) and the identical image-disjoint VBench-I2V split (`436`
train / `24` unseen val pairs, 20-step deterministic ODE): held-out Val
VideoAlign climbed from **`+0.94339 → +1.00201`** peak at step 10 (`+0.05862`,
`16/24` wins) and **`+0.97843`** at step 40 (`+0.03504`, `17/24` wins at step
20, median `+0.0565` at step 30) with `+0.092` peak / `+0.037` final offline
H.264 `MQ_z`, dynamic Farneback optical flow (`2.80–2.97 px/f`), unchanged
`19.94 dB` Frame-0 PSNR (`0.00 dB` drift; static-repeat `-0.206` composite,
shuffled `-0.135` `MQ_z`), mean `rollout_corr/logprob_abs_diff_mean = 2.27e-4`
(max `4.05e-4`), `0/40` nonfinite grad steps, bounded 256-module `s_max` (median
`0.309`), `305.3 s/step`, and `107.44 GiB` peak VRAM/GPU.

Pre-training qualification gates across all three 64B checkpoints
(`Cosmos3-Super-Text2Image@67f2635037e7`, `Cosmos3-Super@db2775806006`,
`Cosmos3-Super-Image2Video@aff3063f8684`) also verified `0` missing/unexpected
keys, exact `256` generation-only LoRA modules (`159.38M` FP32 params, `0`
leakage to unused `lm_head` / `action_proj_*` / `audio_proj_*`), `TP=2` and
`TP=4` rollout parity (`logprob_abs_diff <= 2.22e-4`, including `Cosmos3-Super`
720p I2V at `86.66 GiB`/GPU under `TP=4, FSDP=4` and `Super-Text2Image` Step-0
OCR `0.9005` on 16 unseen `flow_grpo/ocr` prompts), and bit-exact 64B FSDP2
checkpoint save/restore (`122 GiB` checkpoint reproduced Step-2 metrics to 16
significant digits).

## Key Architecture Notes

- **Local checkpoint required:** Load `nvidia/Cosmos3-Edge`, `nvidia/Cosmos3-Nano`, or `nvidia/Cosmos3-Super*` from a local path so `text_tokenizer/chat_template.jinja` resolves properly.
- **FP32 LoRA & 64B Adam `eps`:** Keep `actor_rollout_ref.model.lora_dtype=float32` to prevent BF16 ratcheting and preserve rollout-to-actor parity. On 16B/64B checkpoints (`144`–`256` LoRA modules), use `override_optimizer_config="{eps: 1e-9}"` and `weight_decay=1e-3` so small per-parameter gradients (`~5e-8` RMS on 64B) are not damped by AdamW `eps=1e-8`.
- **Unbatched forward (`B=1`):** `Cosmos3OmniTransformer` requires `ppo_micro_batch_size_per_gpu=1` and `ulysses_sequence_parallel_size=1`.
- **Generation-only LoRA:** Restrict `target_modules` to `['add_q_proj', 'add_k_proj', 'add_v_proj', 'to_add_out']` to exclude frozen understanding layers, the MLP (`relu2` on Edge; `silu` on Nano and Super), and unused sound/action heads.
- **Attention backend:** Default to `attn_backend=native` + `rollout_attn_backend=TORCH_SDPA` (required on Blackwell `sm_100`/B200). Hopper (`sm_90`) can override to `_flash_3_varlen_hub` + `FLASH_ATTN_3_HUB`.
- **Rollout TP & FSDP2 `no_sync`:** On 64B `Cosmos3-Super*`, vLLM-Omni natively supports `ROLLOUT_TP=2` (`DP=2`, `1.78×` faster rollout on 4× B200) and `ROLLOUT_TP=4` (`86.66 GiB`/GPU for 720p I2V). Keep `actor_rollout_ref.actor.use_no_sync_for_gradient_accumulation=False` on models with unused sound/action heads (`Cosmos3-Nano` / `Cosmos3-Super*`).
