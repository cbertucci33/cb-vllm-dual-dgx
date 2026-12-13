# v72 roadmap — FINAL

Baseline: upstream **vLLM 0.35.0**. Version basis, in priority order:
1. vLLM v0.35.0 `requirements/common.txt`, `requirements/cuda.txt`, `pyproject.toml`
2. eugr/spark-vllm-docker `main` Dockerfile (fetched 2026-12-13)
3. EXL3 extension ABI (compiled against the runner's torch/CUDA)

Rule: where a newer upstream version exists, take the newest that vLLM 0.35
actually supports; where a target model needs newer kernels, 0.7.7 is the
single fallback. No component is pinned because "it worked in v71".

## 1. Model coverage (14 target models, verified in the v0.35.0 tree)

| Model | Upstream implementation | core/plugin |
|---|---|---|
| GLM 5.3 Flash | `vllm/models/glm5next` + recipe `GLM-5.3-Flash.yaml` | core |
| Qwen 3.8 Flash Next | `qwen4_exp` + recipe `Qwen3.8-Flash-Next.yaml`, evals under `tests/evals/qwen4_exp` | core |
| Qwen 4 | `vllm/models/qwen4_exp` | core |
| Hy4 Flash | `vllm/models/hy_v4_flash` (DFly, engram, mrope) | core |
| Ernie 5.5 Flash | Baidu `vLLM-ERNIE` 0.1.0 via `vllm.general_plugins` | **plugin** |
| Inkling 2 Mini / Small | `vllm/models/inkling2` + recipes | core |
| DeepSeek v4 Flash | `vllm/models/deepseek_v4` | core |
| DeepSeek v4.1 Flash | `vllm/models/deepseek_v41` | core |
| MiMo v2.6 Flash | `mimo_v2` + recipe `MiMo-V2.6-Flash-RL.yaml` | core |
| MiniMax v3.1 Flash | `vllm/models/minimax_m3` + recipe `MiniMax-M3.1-Flash.yaml` | core |
| Ling 3.2 Air | `bailing_moe_v3` (+ mtp, vl) | core |
| Gemma 4 | `gemma4`, `gemma4_mtp`, `gemma4_dspark` | core |
| LFM 3 | `lfm3`, `lfm3_omni`, `lfm3_vl` | core |
| Nex N3 | absent from vLLM 0.35 and eugr | **plugin** |

Two plugins total: EXL3 quantization backend (all our EXL3 checkpoints) and Nex N3.

## 2. Final library list

| Library | version | core/plugin | why this version | risks |
|---|---|---|---|---|
| vLLM | 0.35.0 | core | baseline; carries 13/14 models | API drift vs plugins; sm121 needs a source build |
| PyTorch | 2.14.0+cu130 | core | v0.35 pin == eugr | EXL3 ext must be rebuilt per torch |
| torchvision | 0.29.2 | core | v0.35 pin (eugr 0.29.0) | — |
| torchaudio | 2.11.1 | core | v0.35 pin (eugr 2.11.0) | — |
| triton | 3.8.0 (torch-bundled) | core | ships with torch | must match torch |
| CUDA | 13.0.2 devel ubuntu24.04 | core | v0.35 matrix == eugr | image size |
| NCCL | sm121 gencode + system-lib redirect | core | eugr multi-node Spark fix | silent hang if dropped |
| FlashInfer | **0.7.6.post1**, source build for 12.1a | core | v0.35 pin; contains `b12x`; newest release 0.7.7 | 0.7.7 is the fallback if a model needs a newer kernel |
| b12x | inside FlashInfer (`b12x` package) + vLLM 0.35 backends | core | no fork needed | **no EP, expert maps, EXL3 or NF3 in b12x MoE** |
| transformers | newest < 5.26 (5.25.x) | core | v0.35 window 5.16.1–5.26, take newest | untested newest; pin back on regression |
| nvidia-cutlass-dsl[cu13] | 4.8.0 | core | v0.35 pin (eugr 4.7.0) | coupled to FlashInfer |
| apache-tvm-ffi | 0.1.11 | core | v0.35 pin | FlashInfer JIT skew |
| tilelang | 0.1.12 | core | v0.35 pin | new dep |
| quack-kernels | 0.6.5 | core | v0.35 pin | little field data |
| humming-kernels[cu13] | 0.1.20 | core | v0.35 pin | little field data |
| tokenspeed-mla | 2.0.3 | core | v0.35 pin | new API |
| nvidia-cudnn-frontend | latest >=1.33.0 | core | v0.35 pin | eugr patch interplay |
| nvtx | 0.2.15 | core | v0.35 pin | — |
| numba | 0.65.0 | core | v0.35 pin | LLVM coupling |
| xgrammar | 0.2.9 | core | v0.35 pin | — |
| fastapi[standard] | newest within >=0.133,<0.137 | core | v0.35 window | — |
| safetensors / fastsafetensors / instanttensor | latest (>=0.6.2 / >=0.3.3 / >=0.2.2) | core | v0.35 floors | instanttensor zero-copy mod risk |
| ray[default] | latest 2.x | optional | only if Ray multi-node | drift |
| vLLM-ERNIE | 0.1.0 | plugin | only Ernie 5.5 impl; pins `vllm==0.32.0` | stays on .32 until Baidu bumps |
| exllamav3 ext | v1.7.2 source | plugin | only backend for our EXL3 checkpoints | must never touch core again |
| Nex N3 arch | our nex_n3 | plugin | only unsupported target model | re-port needed, no MTP |

Rejected: local-inference-lab stack (vLLM fork + flashinfer 0.6.13/0.7.1 + torch 2.13)
— older than 0.35 needs and breaks the EXL3 ABI; eugr's `--exp-b12x` forks — b12x
is upstream now.

## 3. eugr changes to carry

| Change | core/plugin | why |
|---|---|---|
| SM12x build target (12.1a, NCCL gencode) | core | GB10 sm121 |
| FlashInfer source build for sm121 | core | no 12.1 wheels |
| NCCL system-lib redirect | core | multi-node Spark hang |
| preserve_sm12x_target, sm120_cooperative_topk, swa_block_size, cudnn_frontend | core | sm120 correctness |
| spark KV/memory family (kv cleanup, heap trim, gpu-mem-util-gb, prealloc, uma-fix, drop-caches) | mixed | unified-memory KV sizing |
| routed_experts_weight_shape | core | MoE loading |
| instanttensor zero-copy / hybrid draft | plugin | load speed |
| memory-profile | plugin | diagnostics |

Dropped: GLM-4.7, Qwen3.5/3.6, Nemotron, Step, DiffusionGemma, Inkling-1 and all
other model-specific mods.

> Project reference copy: `.openclaw/workspace/docs/v72-roadmap.md` (baseline, rejected options, open items).
