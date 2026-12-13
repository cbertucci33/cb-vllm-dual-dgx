# v72 roadmap — vLLM 0.35 + libraries + eugr patchset

Sources: v71 image build log (`build-71.log`, node-1 spark-vllm-docker),
vLLM v0.35.0 requirements/pyproject (fetched), eugr README mods section and
`docker/patch_*.py` list, our own plugin inventory.

Decision rules used:
- **Pin** anything in the compiled/runtime ABI: torch trio, CUDA, flashinfer,
  tvm-ffi, cutlass-dsl, triton, numba, xgrammar, and the vLLM-pinned kernel libs.
- **Latest within vLLM's bound** for pure-Python/loading utilities: transformers
  (chosen 5.24.1, tested in v71), fastsafetensors, instanttensor, ray, hub libs.
- **Core** = must be inside the image (build-time kernel/arch patches, vLLM
  itself). **Plugin** = attached at runtime through entry points/mods, never
  editing the vLLM tree.

## A. Core runtime stack

| Library | version | core or plugin? | why this version | why core/plugin | risks |
|---|---|---|---|---|---|
| vLLM | 0.35.0 (tag v0.35.0) | core | Target baseline; ships `vllm/models/hy_v4` + `hy_v4_flash` (verified in repo tree) | It is the runner | API churn breaks eugr patches and our plugins; sm121 not in stock kernels |
| PyTorch | 2.14.0+cu130 | core | v0.35 pin; same as v71 | ABI for every kernel | aarch64 cu130 wheels; flashinfer must rebuild against it |
| torchvision | 0.29.2 | core | v0.35 pin (v71 had 0.29.0) | Matches torch | none on GB10 |
| torchaudio | 2.11.1 | core | v0.35 pin (v71 2.11.0) | Matches torch | minor |
| triton | 3.8.0 (torch-bundled) | core | v71 used 3.8.0; vLLM does not pin separately | Kernel compiler | Must not drift from torch |
| FlashInfer | 0.7.6.post1, source build | core (build) | v0.35 pin; must compile sm121 cubin + jit caches (v71 shipped 0.7.7) | Attention/MLA kernels | Cold-build deadlock seen before; source build is fragile |
| CUDA toolkit | 13.0.2 devel ubuntu24.04 | core | eugr base image; matches cu130 wheels | Build environment | Large image; toolchain pin |
| NCCL | sm121 gencode; system libnccl redirect | core | eugr pin; fixes DGX Spark multi-node hangs (vllm#42354) | Fabric TP | Silent multi-node hang if mismatch |
| transformers | 5.24.1 | core | Inside 0.35 window (>=5.16.1,<5.26); v71-proven | Model configs/tokenizers | 5.25/5.26 untested against our model code |
| nvidia-cutlass-dsl[cu13] | 4.8.0 | core | v0.35 pin (v71 4.7.0) | FA4 cute kernels | Coupled to flashinfer build |
| apache-tvm-ffi | 0.1.11 | core | v0.35 pin (v71 0.1.12 — downgrade) | FlashInfer JIT | Skew with flashinfer |
| tilelang | 0.1.12 | core | v0.35 pin | Kernel DSL | new dep |
| quack-kernels | 0.6.5 | core | v0.35 pin (FA4/MSA) | Required by 0.35 | Little field data |
| humming-kernels[cu13] | 0.1.20 | core | v0.35 pin (quant GEMM) | Required by 0.35 | Little field data |
| tokenspeed-mla | 2.0.3 | core | v0.35 pin; replaces v71's tokenspeed-triton 3.9.10 | MLA spec decode | Different package/API |
| nvidia-cudnn-frontend | >=1.33.0 | core | v0.35 pin; pairs with eugr cap patch | Conv/attention | Patch interplay |
| nvtx | 0.2.15 | core | v0.35 pin | Profiling | trivial |
| numba | 0.65.0 | core | v0.35 pin | N-gram spec decode | LLVM/numPy coupling |
| xgrammar | 0.2.9 | core | v0.35 pin | Structured output | — |
| fastapi[standard] | >=0.133.0,<0.137.0 | core | v0.35 window | API server | eugr override uses same window |
| safetensors | >=0.6.2 | core | MXFP4 dtypes | Loading | — |
| fastsafetensors | >=0.3.3 (latest) | core | v0.35 min; load speed | Dependency | API drift minor |
| instanttensor | >=0.2.2 (latest) | core | v0.35 min; used in v71 | Fast loading | eugr zero-copy mod risk |
| ray[default] | latest 2.x | core (optional) | Not pinned by vLLM; only for Ray multi-node | Orchestration | Drift vs vLLM ray utils |

## B. eugr patchset (baseline: eugr/main 622cb10, 2026-12-09)

| Change | version/ref | core or plugin? | why | why core/plugin | risks |
|---|---|---|---|---|---|
| SM12x build target (TORCH_CUDA_ARCH_LIST=12.1a, NCCL gencode) | eugr Dockerfile | core | GB10 is sm121; stock builds omit it | Build-time only | Rebuild must carry it; silent sm90 fallback |
| preserve_sm12x_target | docker patch | core | Keeps 12.1a when vLLM sets archs | Build-time source | Drifts per release |
| FlashInfer source build (sm121 cubin + jit) | Dockerfile | core | Wheels lack sm121 | Kernel build | Fragile; long build |
| b12x series (exp-b12x, scale swizzle, c128a topk, moe tuning memory/batch) | docker patches | core | B12X DSv4 kernels on Spark | Kernel-level | Experimental; rebase to 0.35 unknown |
| spark KV/memory family (spark_kv_cache_cleanup, startup_heap_trim, gpu-mem-util-gb, kv-cache-prealloc-cleanup, uma-fix, drop-caches) | patches + mods | mixed: startup patches core, policy mods plugin | Unified-memory KV sizing on GB10 | Startup path must be in-image; policy is runtime | Memory accounting changes each release |
| sm120_cooperative_topk, swa_block_size, topk_softplus_sqrt, cudnn_frontend | docker patches | core | sm120 correctness fixes | Build/source | Rebase per release |
| routed_experts_weight_shape, autogptq symmetric MoE qzeros | docker patches | core | MoE weight loading correctness | Source | Only if those formats are used |
| instanttensor-zero-copy, instanttensor-hybrid-draft-loader | runtime mods | plugin | Load speed, draft weights | Opt-in runtime | Experimental |
| memory-profile, drop-caches | runtime mods | plugin | Diagnostics / cache hygiene | Runtime | none |
| Model packs: GLM fixes, Qwen templates/autoround/marlin/coder, Nemotron, Step-3.7, DiffusionGemma, Inkling, radixark-dspark, dspark-instanttensor | runtime mods | plugin (per model) | Only if we serve those models | Keep core clean | Drift; not needed for Hy4/Ernie |
| use-official-vllm / use-ngc-vllm | runtime mods | plugin | Base-image compatibility (git, earlyoom, NCCL redirect) | Runtime | — |
| apply-vllm-pr (runtime PR layering) | tooling | plugin-style | Python-only PRs without rebuild | Runtime | Rejected for CUDA/source changes |

## C. Our own plugins

| Library | version | core or plugin? | why this version | why core/plugin | risks |
|---|---|---|---|---|---|
| EXL3 quantization (exl3.py + ext) | our branch, post-restore | plugin | Must not patch core again | Today's defect came from editing core | vLLM API churn; ext rebuild per torch |
| Ernie stack: vllm-ernie / spark-ernie-vllm-plugin / ernie-5.5-dgx-spark | 0.1.0 / 0.1.0 / 0.6.0 | plugin | Working set extracted from ernie-32 | Model support | v71 gaps: sink backend routing, kv_cache_packing |
| Hy4 / DFly | upstream 0.35 | core | Now baked in | vLLM owns it | Drop our loader; verify feature parity |
| Ling PLE/engram | parked | plugin | Model-specific graft | Core stays clean | Needs re-port; perf work separate |
| Nex N3 | parked | plugin | Arch-only, no MTP | Core stays clean | Revisit when final weights ship |
| Parsers (ling3, ernie5) | ours | plugin | Model-specific | Core stays clean | Parser API drift |

## Open decisions

1. FlashInfer: build exactly 0.7.6.post1 from source (matches vLLM pin) or keep
   v71's 0.7.7? Recommendation: start with the pin, prove it, then try 0.7.7.
2. b12x series: does 0.35 still need it for DSv4/Hy4, or did upstream absorb it?
   Needs a code diff before we carry it.
3. transformers: lock 5.24.1 (tested) or move to latest within window? Lock first.
4. Ernie on 0.35: the two known gaps remain; port is plugin work, not packaging.
