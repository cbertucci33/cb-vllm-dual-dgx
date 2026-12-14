# v72 Reference — Baseline, Models, and Pinned Stack

Status: **final as of 2026-12-13**, approved with the caveat that it will be
revised as we build and test. This is the reference for what v72 is built on.

Owner decisions applied:
- Baseline is upstream **vLLM 0.35.0**; core stays upstream, models live in plugins.
- Libraries are chosen by what the target versions require — never "it worked in v71".
- Ernie 5.5 stays on a 0.32 image for now; porting it forward is a later work item.
- Newer than the local-inference-lab pins is allowed and chosen.
- b12x is required (used by many models) and is native in vLLM 0.35.

## 1. Target models (14)

| Model | Upstream implementation (v0.35.0 tree) | core/plugin |
|---|---|---|
| GLM 5.3 Flash | `vllm/models/glm5next` + `recipes/models/zai-org/GLM-5.3-Flash.yaml` | core |
| Qwen 3.8 Flash Next | `qwen4_exp` + `recipes/models/Qwen/Qwen3.8-Flash-Next.yaml`, evals under `tests/evals/qwen4_exp` | core |
| Qwen 4 | `vllm/models/qwen4_exp` | core |
| Hy4 Flash | `vllm/models/hy_v4_flash` (DFly, engram, mrope) | core |
| Ernie 5.5 Flash | Baidu `vLLM-ERNIE` 0.1.0, `vllm.general_plugins` | **plugin** |
| Inkling 2 Mini | `vllm/models/inkling2` + `Inkling-2-Mini.yaml` | core |
| Inkling 2 Small | same + `Inkling-2-Small.yaml`, `-MXFP8` | core |
| DeepSeek v4 Flash | `vllm/models/deepseek_v4` | core |
| DeepSeek v4.1 Flash | `vllm/models/deepseek_v41` | core |
| MiMo v2.6 Flash | `mimo_v2` + `MiMo-V2.6-Flash-RL.yaml` | core |
| MiniMax v3.1 Flash | `vllm/models/minimax_m3` + `MiniMax-M3.1-Flash.yaml` | core |
| Ling 3.2 Air | `bailing_moe_v3` (+ `_mtp`, `_vl`) | core |
| Gemma 4 | `gemma4`, `gemma4_mtp`, `gemma4_dspark`, `gemma4_mm` | core |
| LFM 3 | `lfm3`, `lfm3_omni`, `lfm3_vl` | core |
| Nex N3 | none | **plugin** |

Model set summary: 12 core, 2 plugins (Ernie 5.5, Nex N3). Every model additionally
needs the **EXL3 plugin** when served from our EXL3 checkpoints. Total plugin
surface: three (EXL3, Ernie until upstream, Nex N3).

## 2. Pinned stack

| Library | Version | core/plugin | Source of the version |
|---|---|---|---|
| vLLM | 0.35.0 | core | chosen baseline |
| PyTorch | 2.14.0+cu130 | core | v0.35 pin == eugr |
| torchvision | 0.29.2 | core | v0.35 pin (eugr 0.29.0) |
| torchaudio | 2.11.1 | core | v0.35 pin (eugr 2.11.0) |
| triton | 3.8.0 (torch-bundled) | core | torch |
| CUDA | 13.0.2 devel ubuntu24.04 | core | v0.35 matrix == eugr |
| NCCL | sm121 gencode + system-lib redirect | core | eugr fix |
| FlashInfer | 0.7.6.post1, source build for 12.1a | core | v0.35 pin; contains `b12x`, which appears in 0.7.6.post1 and 0.7.7 but not 0.7.1 |
| b12x | inside FlashInfer + vLLM 0.35 backends | core | vLLM `docs/features/quantization/b12x.md` |
| transformers | newest < 5.26 (5.25.x) | core | v0.35 window 5.16.1–5.26 |
| nvidia-cutlass-dsl[cu13] | 4.8.0 | core | v0.35 pin (eugr 4.7.0) |
| apache-tvm-ffi | 0.1.11 | core | v0.35 pin |
| tilelang | 0.1.12 | core | v0.35 pin |
| quack-kernels | 0.6.5 | core | v0.35 pin |
| humming-kernels[cu13] | 0.1.20 | core | v0.35 pin |
| tokenspeed-mla | 2.0.3 | core | v0.35 pin |
| nvidia-cudnn-frontend | latest >=1.33.0 | core | v0.35 pin |
| nvtx | 0.2.15 | core | v0.35 pin |
| numba | 0.65.0 | core | v0.35 pin |
| xgrammar | 0.2.9 | core | v0.35 pin |
| fastapi[standard] | newest within >=0.133,<0.137 | core | v0.35 window |
| safetensors | latest >=0.6.2 | core | v0.35 floor |
| fastsafetensors | latest >=0.3.3 | core | v0.35 floor |
| instanttensor | latest >=0.2.2 | core | v0.35 floor |
| ray[default] | latest 2.x | optional | only if Ray multi-node |
| vLLM-ERNIE | 0.1.0 | plugin | pins `vllm==0.32.0` |
| exllamav3 ext | v1.7.2 source | plugin | only EXL3 backend |
| Nex N3 arch | `nex_n3` (post-scrub) | plugin | ours |

## 3. eugr changes to carry

| Change | core/plugin | Why |
|---|---|---|
| SM12x build target (12.1a, NCCL gencode) | core | GB10 is sm121; stock builds omit it |
| FlashInfer source build for sm121 | core | no sm121 wheels published |
| NCCL system-lib redirect | core | fixes multi-node Spark hangs |
| preserve_sm12x_target, sm120_cooperative_topk, swa_block_size, cudnn_frontend | core | sm120 correctness |
| spark KV/memory family (kv cleanup, heap trim, gpu-mem-util-gb, prealloc, uma-fix, drop-caches) | mixed | unified-memory KV sizing |
| routed_experts_weight_shape | core | MoE loading correctness |
| instanttensor zero-copy / hybrid draft | plugin | load speed |
| memory-profile | plugin | diagnostics |

## 4. Rejected, with the reason

| Option | Why rejected |
|---|---|
| local-inference-lab vLLM fork (`main`, `dev/karmic-kraken`) | pins flashinfer 0.6.13 / 0.7.1 and torch 2.13.0; older than vLLM 0.35 needs, and torch 2.13 breaks the EXL3 ext ABI |
| local-inference-lab flashinfer fork @ `9873d7a3` | ~v0.7.2 base + 89 b12x commits; superseded by released flashinfer 0.7.6.post1 |
| eugr `--exp-b12x` preset | it is the same pair of forks; b12x ships in upstream flashinfer now |
| eugr `FLASHINFER_REF=main` | unreproducible builds; we pin 0.7.6.post1 instead |
| GLM-4.7, Qwen 3.5/3.6, Nemotron, Step, DiffusionGemma, Inkling-1 mods | out of the target model set |

## 5. Hard constraints that shape later work

- **b12x MoE supports no expert parallelism, no expert maps, no EXL3, no NF3.**
  EXL3 checkpoints and EP deployments cannot use `--moe-backend b12x`. b12x linear
  is fine for FP8/NVFP4/MXFP8/MXFP4.
- **Ernie 5.5 cannot run on 0.35** until `vLLM-ERNIE` raises its `vllm==0.32.0` pin.
- **EXL3 must stay a plugin** through `vllm.general_plugins`; nothing EXL3-specific
  goes into core again.
- No sm121 FlashInfer wheels exist — the source build is mandatory, not a preference.

## 6. Open items

1. Build the v72 image on node-2 (baseline + section 3 patches) and boot a dense model.
2. Repackage EXL3 as a true `vllm.general_plugins` package.
3. Port Ernie 5.5 forward to 0.35 once the core work is done.
4. Nex N3 plugin re-port from the old nex_n3 code.
5. Test model: `MikeRoz/GLM-Steam-320B-A18B-v2-4.10bpw-h6-sc-exl3` on node-1 —
   `Glm5NextForConditionalGeneration`, EXL3 1.6.7, 4.09 bpw, MTP heads, vision tower.
   Exercises the GLM 5.3 core path, EXL3 1.6.7 checkpoint compatibility against ext
   1.7.2, MTP, and multimodal loading in one run.

## 7. Verification notes

- Upstream paths above were read from the `v0.35.0` git tree (`git/trees?recursive=1`,
  9966 paths) and individual raw files, 2026-12-13.
- eugr values read from `eugr/spark-vllm-docker` `main`: Dockerfile ARGs and
  `build-and-copy.sh` (`EXP_B12X_*`, `FLASHINFER_*`).
- `vLLM-ERNIE` `pyproject.toml` on `main`: `dependencies = ["vllm==0.32.0"]`.
- Registry check: core has `Ernie4_5_MoeForCausalLM`, `ErnieMTPModel` — no Ernie 5.5.
- Repo copy of the technical roadmap: `docs/roadmap-v72.md`
  (branch `72-dev`, commit `51954bccd3`).

## 8. Build and image (2026-12-13)

- Dockerfile: `docker/Dockerfile.v72` on branch `72-dev` (commit `38690cd9b2`).
- Two stages. Stage `build` installs apt/build tools, uv, torch 2.14.0+cu130, vLLM 0.35 deps,
  FlashInfer 0.7.6.post1 from source for 12.1a (cubin wheel pulled, never built — its backend hangs),
  the vLLM build deps, then vLLM from a **clean clone** of `v72-prs`. Stage 2 is the CUDA base plus
  `python3.12` + runtime libs + `COPY --from=build /opt/venv`.
- Never build from a live working tree: `COPY vllm-build` where `vllm-build` is `git clone --branch v72-prs`.
  A build once shipped branch `pr-49026` because the working tree was checked out there.
- `UV_LINK_MODE`/cache mounts matter: the first image was 78.5 GB, 29 GB of it a uv wheel cache and 14 GB
  build trees. `rm -rf` in a later layer does not shrink an image — the bytes stay in the earlier layer.
- Current image: `vllm-cb:v72`, **35.2 GB**.
- Verified inside the image with `--gpus all`: `cuda_available True`, device `NVIDIA GB10`,
  capability `(12, 1)`, `nvcc`/`ptxas` at `/usr/local/cuda/bin`, triton 3.8.0,
  torch 2.14.0+cu130, vllm 0.35.1.dev9+gb86590b33, flashinfer 0.7.6.post1, `b12x` present.
