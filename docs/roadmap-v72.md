# v72 roadmap (corrected) — vLLM 0.35, target models, version choices

Basis for version choices, in this order:
1. vLLM v0.35.0 `requirements/common.txt`, `requirements/cuda.txt`, `pyproject.toml`
2. eugr/spark-vllm-docker `main` Dockerfile (fetched 2026-12-13): CUDA 13.0.2,
   TORCH_VERSION=2.14.0, TORCHVISION=0.29.0, TORCHAUDIO=2.11.0, CUTLASS_DSL=4.7.0,
   TORCH_CUDA_ARCH_LIST=12.1a, FLASHINFER_REF=main (source build), VLLM_REF=main
3. EXL3 plugin ABI: exllamav3_ext is compiled against the same torch/CUDA as the
   runner; it does not depend on flashinfer or transformers.

No "it worked in v71" arguments are used. Where vLLM's pin is older than eugr
or an upstream fix exists, the newer one is chosen and the risk stated.

## Model support in vLLM 0.35 core (verified paths)

| Model | Upstream implementation | core/plugin |
|---|---|---|
| GLM 5.3 Flash | `vllm/models/glm5next` + recipe `GLM-5.3-Flash.yaml` | core |
| Qwen 3.8 Flash Next | implemented under `qwen4_exp`; recipe `Qwen3.8-Flash-Next.yaml`, eval configs under `tests/evals/qwen4_exp` | core |
| Qwen 4 | `vllm/models/qwen4_exp` | core |
| Hy4 Flash | `vllm/models/hy_v4_flash` (+ DFly, engram, mrope) | core |
| Ernie 5.5 Flash | **plugin only**: Baidu `vLLM-ERNIE` (0.1.0) via `vllm.general_plugins`. Core has only Ernie4_5 (`Ernie4_5_MoeForCausalLM`, `ErnieMTPModel`) | **plugin** |
| Inkling 2 Mini / Small | `vllm/models/inkling2` + recipes | core |
| DeepSeek v4 Flash | `vllm/models/deepseek_v4` | core |
| DeepSeek v4.1 Flash | `vllm/models/deepseek_v41` (engram, mhc, dspark, specialized decode) | core |
| MiMo v2.6 Flash | `mimo_v2` + recipe `MiMo-V2.6-Flash-RL.yaml` | core |
| MiniMax v3.1 Flash | `vllm/models/minimax_m3` + recipe `MiniMax-M3.1-Flash.yaml` | core |
| Ling 3.2 Air | `bailing_moe_v3` (+ mtp, vl) | core |
| Gemma 4 | `gemma4`, `gemma4_mtp`, `gemma4_dspark` | core |
| LFM 3 | `lfm3`, `lfm3_omni`, `lfm3_vl` | core |
| Nex N3 | absent from vLLM 0.35 and eugr | **plugin** |

Additionally, every model below is only servable in our checkpoints through the
**EXL3 quantization backend**, which upstream vLLM does not have: that stays a
**plugin** for all of them.

## Library table

| Library | version | core/plugin | why this version (v0.35 pin / eugr / EXL3) | why core/plugin | risks |
|---|---|---|---|---|---|
| vLLM | 0.35.0 (tag) | core | Chosen baseline; ships the 13 of 14 target models above | Runner | API churn vs plugins; sm121 not in stock build |
| PyTorch | 2.14.0+cu130 | core | v0.35 pin; eugr main also 2.14.0; EXL3 ext must compile against it | ABI | Newer torch breaks both vLLM and ext ABI |
| torchvision | 0.29.2 | core | v0.35 pin (eugr still ships 0.29.0) | Matches torch | minor |
| torchaudio | 2.11.1 | core | v0.35 pin (eugr 2.11.0) | Matches torch | minor |
| triton | 3.8.0 (torch-bundled) | core | Torch pin; no independent newer in either source | Kernels | Must match torch |
| FlashInfer | **0.7.6.post1**, built from source for 12.1a | core (build) | v0.35 pins `flashinfer-python==0.7.6.post1`; newest release is 0.7.7 (0.7.8rc3 pre-release). Taking the pin = the version vLLM 0.35 is tested against; no sm121 wheels exist, so we compile either way. eugr pins no version at all (`FLASHINFER_REF=main`) | Attention/MLA kernels | 0.7.7 is the fallback if a target model needs a newer kernel; requires diffing the API vLLM calls |
| local-inference-lab stack (for reference) | vLLM fork `main` pins flashinfer-python **0.6.13** + cutlass-dsl 4.5.2; vLLM fork `dev/karmic-kraken` pins flashinfer-python **0.7.1** + cubin 0.7.1 + cutlass-dsl 4.7.1 + torch 2.13.0; flashinfer fork @ `9873d7a3` is a ~v0.7.2 base (its cutlass pin is 4.7.1, the last release before upstream moved to 4.8.0) plus 89 b12x commits | not adopted | older than what vLLM 0.35 needs | — | taking it means vLLM fork + torch 2.13, incompatible with vLLM 0.35 (torch 2.14) and our EXL3 ext |
| B12X | ships inside FlashInfer (`b12x` package, `flashinfer-python>=0.7.2`); vLLM 0.35 has the backends in core (`v1/attention/backends/b12x.py`, `fused_moe/b12x.py`, linear mxfp4/mxfp8/nvfp4/scaled_mm) | core | us no longer needs eugr's fork: his `--exp-b12x` preset is a pair of forks (`local-inference-lab/vllm` @ `dev/karmic-kraken`, `local-inference-lab/flashinfer` @ `9873d7a3`, torch 2.13.0) shipped as `eugr/spark-vllm-b12x:latest` | Upstream 0.35 carries it | **b12x MoE does not support expert parallelism, expert maps, EXL3, or NF3** — unusable for our EXL3 checkpoints and for EP; usable for FP8/NVFP4/MXFP4 linear + MoE |
| vLLM-ERNIE | 0.1.0 (`main`), `dependencies=["vllm==0.32.0"]` | plugin | only Ernie 5.5 implementation; hard-pins vLLM 0.32.0 | core must stay upstream | cannot run on 0.35 until Baidu bumps the pin |
| CUDA | 13.0.2 devel ubuntu24.04 | core | Same in vLLM wheel matrix and eugr | Build env | large image |
| NCCL | sm121 gencode + system-lib redirect | core | eugr; upstream fix for Spark multi-node hangs | Fabric TP | silent hang if lost |
| transformers | newest < 5.26 (5.25.x) | core | v0.35 window >=5.16.1,<5.26; choose newest allowed, not v71's 5.24.1 | Model configs/tokenizers | Newest-untested; can pin back if a model regresses |
| nvidia-cutlass-dsl[cu13] | 4.8.0 | core | v0.35 pin (eugr 4.7.0 is older) | FA4 kernels | Coupled to flashinfer |
| apache-tvm-ffi | 0.1.11 | core | v0.35 pin | FlashInfer JIT | skew with flashinfer |
| tilelang | 0.1.12 | core | v0.35 pin | kernel DSL | new dep |
| quack-kernels | 0.6.5 | core | v0.35 pin | required by 0.35 | little field data |
| humming-kernels[cu13] | 0.1.20 | core | v0.35 pin | quant GEMM | little field data |
| tokenspeed-mla | 2.0.3 | core | v0.35 pin (supersedes v71's tokenspeed-triton) | MLA spec decode | new API |
| nvidia-cudnn-frontend | latest >=1.33.0 | core | v0.35 pin | attention | eugr cap patch interplay |
| nvtx | 0.2.15 | core | v0.35 pin | profiling | — |
| numba | 0.65.0 | core | v0.35 pin | n-gram spec | LLVM coupling |
| xgrammar | 0.2.9 | core | v0.35 pin | structured output | — |
| fastapi[standard] | newest within >=0.133,<0.137 | core | v0.35 window | API server | — |
| safetensors | latest >=0.6.2 | core | v0.35 floor for MXFP4/F4 dtypes | loading | — |
| fastsafetensors | latest | core | v0.35 floor 0.3.3; loading speed | dep | minor |
| instanttensor | latest | core | v0.35 floor 0.2.2; eugr mods depend on it | loading | zero-copy mod risk |
| ray[default] | latest 2.x | core (optional) | only if Ray multi-node is used | orchestration | drift |
| exllamav3/ext (EXL3) | v1.7.2 source | plugin | Only backend for our EXL3 checkpoints; needs torch 2.14 ABI | Must not touch core again | API churn; rebuild per torch; today's hang came from here |
| Nex N3 arch | our nex_n3 (post-scrub) | plugin | Only unsupported target model | core stays upstream | needs future re-port; no MTP |

## eugr changes that matter for this model set

| Change | core/plugin | why |
|---|---|---|
| SM12x build target (12.1a, NCCL gencode) | core | GB10 sm121; stock builds omit it |
| FlashInfer source build for sm121 | core | wheels lack 12.1 |
| NCCL system-lib redirect | core | multi-node Spark hang fix |
| preserve_sm12x_target, sm120_cooperative_topk, swa_block_size, cudnn_frontend | core | sm120 correctness |
| b12x series | core (only if 0.35 + DSv4/Hy4 need it) | must be diffed against 0.35 before carrying |
| spark KV/memory family (kv cleanup, heap trim, gpu-mem-util-gb, prealloc, uma-fix, drop-caches) | mixed | unified-memory KV sizing |
| routed_experts_weight_shape | core | MoE loading correctness |
| instanttensor zero-copy / hybrid draft | plugin | load speed |
| memory-profile | plugin | diagnostics |

Not carried: GLM-4.7, Qwen3.5/3.6, Nemotron, Step, DiffusionGemma, Inkling-1, and
other model-specific mods — those models are out of scope.
