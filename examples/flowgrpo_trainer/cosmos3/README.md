# Train Cosmos3 with FlowGRPO (V1 Sync Trainer)

Online LoRA FlowGRPO recipes for NVIDIA Cosmos3 visual world models covering
Text-to-Image (T2I) and first-frame Image-to-Video (I2V) through the shared
`verl_omni/pipelines/cosmos3_flow_grpo/` adapter package.

> **Checkpoint license notice:** Hugging Face Cosmos3 checkpoints are governed
> by NVIDIA's model license terms rather than `verl-omni`'s Apache-2.0 license.
> Review and accept the applicable model license terms before downloading weights.

## Support Matrix

| Checkpoint | Params | T2I | First-Frame I2V | Status |
| --- | ---: | --- | --- | --- |
| `nvidia/Cosmos3-Edge` | 4B | `640x640`, `shift=3.0`, `sde` | `480x832`, `shift=12.0`, `cps` | Qualified (1x H100 80 GB) |
| `nvidia/Cosmos3-Nano` | 16B | `1024x1024`, `shift=3.0`, `sde` | `720x1280`, `shift=10.0`, `cps` | Pending qualification |
| `nvidia/Cosmos3-Super-Text2Image` | 64B | `1024x1024`, `shift=3.0`, `sde` | Unsupported (rejected) | Pending qualification |
| `nvidia/Cosmos3-Super` | 64B | `1024x1024`, `shift=3.0`, `sde` | `720x1280`, `shift=10.0`, `cps` | Pending qualification |
| `nvidia/Cosmos3-Super-Image2Video` | 64B | Unsupported (rejected) | `480x832`, `base_fps=16`, `shift=5.0` | Pending qualification |

Distilled `4Step` checkpoints and quantized `*-FP8` variants are intentionally
rejected at capability-inspection time.

## Data Preparation

### T2I (Pick-a-Pic v1 SFW / Flow-GRPO text splits)

```bash
python3 examples/flowgrpo_trainer/data_process/cosmos3_t2i.py \
    --output-dir "$WORKSPACE/data/pickapic_v1/cosmos3_t2i" \
    --train-size 4096 \
    --validation-size 128
```

To use local `train.txt` and `test.txt` prompt files instead of the Hugging Face
Pick-a-Pic dataset, pass `--input-dir /path/to/prompts`.

### First-Frame I2V (JSONL with condition images)

Each JSONL line provides `prompt` and `image` (path relative to `--input-dir`).
Negative prompts stay text-only (no `<image>` placeholder).

```bash
python3 examples/flowgrpo_trainer/data_process/cosmos3_i2v.py \
    --input-dir "$WORKSPACE/data/cosmos3_i2v_raw" \
    --output-dir "$WORKSPACE/data/cosmos3_i2v"
```

## Launch

### Cosmos3-Edge (4B) T2I with PickScore

```bash
MODEL_PATH=/path/to/Cosmos3-Edge \
    bash examples/flowgrpo_trainer/cosmos3/run_cosmos3_edge_t2i_pickscore_lora_v1.sh
```

### Cosmos3-Edge (4B) First-Frame I2V with VideoAlign

Download `KlingTeam/VideoReward` (providing `checkpoint-11352/model.pth`) and
`Qwen/Qwen2-VL-2B-Instruct`, then run:

```bash
MODEL_PATH=/path/to/Cosmos3-Edge \
VIDEOALIGN_MODEL_PATH=/path/to/VideoReward/checkpoint-11352/model.pth \
VIDEOALIGN_BASE_MODEL_PATH=/path/to/Qwen2-VL-2B-Instruct \
    bash examples/flowgrpo_trainer/cosmos3/run_cosmos3_edge_i2v_videoalign_lora_v1.sh
```

## Cosmos3-Edge (4B) Qualification Summary

Verified on 1x NVIDIA H100 80 GB (`torch==2.14.0+cu132`, `vllm==0.33.0`,
`diffusers==0.43.0`, `nvidia/Cosmos3-Edge@09e9b1216e26`):

- **Zero-update rollout vs. actor parity (`TORCH_SDPA` / `native`):**
  - T2I (`640x640`, 16 steps, `shift=3.0`, `cfg=5.0`, crossing `[400, 1000]` CFG window):
    `mean_abs_lp_diff = 2.01e-4`, early window `[0..7]` ratio `[0.999925, 0.999996]`,
    rollout `1.47s` (9.19 GB VRAM); all 224 LoRA tensors nonzero finite grads, 0 frozen grads,
    incremental single-layer `load_weights` overwrite & restore verified bit-exact.
  - I2V (`480x832`, 25 frames @ 24 FPS, 10 steps, `shift=12.0`, `cfg=6.0`, `cps`):
    `mean_abs_lp_diff = 1.48e-4`, ratio `[0.999196, 1.000001]`, rollout `1.43s` (12.48 GB VRAM).
- **FA3 parity (`FLASH_ATTN_3_HUB` / `_flash_3_varlen_hub`):**
  - T2I `mean_abs_lp_diff = 1.89e-4` (early `[0..7]` ratio `[0.999944, 1.000007]`);
    I2V `mean_abs_lp_diff = 1.54e-4` (ratio `[0.999191, 1.000006]`).
- **T2I PickScore V1 sync FlowGRPO (`640x640`, `batch=4`, `n=4`, 10+1 steps):**
  - 16-prompt matched held-out PickScore (`30 steps`, `cfg=5.0`, `seed=42`): native `UniPC` = `0.7026`,
    step-0 FlowMatch ODE = `0.7234`, step-10 checkpoint = `0.7177` (bit-exact `0.7177327051758766`
    on checkpoint save/restore), resumed step-11 = `0.7190`.
  - Post-LoRA-sync parity across all steps: `logprob_abs_diff_mean = 3.87e-5..9.36e-4`,
    `ppl_ratio = 1.000033..1.000937`, `pg_clipfrac = 0.0`, `nonfinite_grad_steps = 0`, `~73s/step`.
- **I2V VideoAlign V1 sync FlowGRPO (`480x832`, 25 frames @ 24 FPS, `batch=2`, `n=2`, 2 steps):**
  - Motion sanity (`KlingTeam/VideoReward`): generated 25f `(VQ=5.817, MQ=5.622, TA=4.009)` vs.
    static-repeat `(VQ=6.393, MQ=5.342, TA=3.196)` and shuffled-frames `(VQ=6.040, MQ=5.653, TA=3.733)`.
  - Step-2 post-LoRA-sync parity: `logprob_abs_diff_mean = 1.86e-5`, `ppl_ratio = 1.000019`,
    `pg_clipfrac = 0.0`, `nonfinite_grad_steps = 0`, `44.96s/step` (`2.28s` per 25-frame clip).

## Key Architecture Notes

- **Tokenizer path:** Always point `actor_rollout_ref.model.tokenizer_path` to
  `<checkpoint>/text_tokenizer` so `chat_template.jinja` loads cleanly.
- **Unbatched Diffusers replay:** `Cosmos3OmniTransformer` expects unbatched
  `B=1` inputs; keep `ppo_micro_batch_size_per_gpu=1` and
  `ulysses_sequence_parallel_size=1`.
- **Generation-only LoRA targets:** Restrict `target_modules` to
  `['add_q_proj', 'add_k_proj', 'add_v_proj', 'to_add_out']` and set
  `fsdp_layer_prefixes="['layers.']"` so LoRA never attaches to frozen
  understanding projections or `Edge`'s `relu2` MLP (which has no `gate_proj`).
- **Attention pairing:** Recipes default to `attn_backend=native` paired with
  `rollout_attn_backend=TORCH_SDPA` for deterministic parity; Hopper/Blackwell
  runs may override to `_flash_3_varlen_hub` + `FLASH_ATTN_3_HUB`.
