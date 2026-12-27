# cb-vllm-dual-dgx

A vLLM build for two-node DGX-class systems, based on vLLM 0.35.

## Validated

Models:

Dual Node
- GLM 5 Next (GLM-Steam), EXL3 with vision and MTP
- Ernie 5.5 Flash

Quantization formats:

- EXL3 quants
- NVIDIA FP4 / MXFP4 quants

Features:

- Host-pinned KV cache option for integrated-memory GPUs
- DGX Spark (GB10) kernel selection and large-GEMM splitting

## In development

New model support, quantization formats and features land in the `dev` branch
continuously; `main` only moves when a release is cut.

## Branches

| Branch | Purpose |
| --- | --- |
| `main` | Current release (Release 11) |
| `dev` | Ongoing work |
| `release-9` | Previous archived release |

## Dependencies

The build recipe is `docker/Dockerfile.v72` (CUDA 13.0.2, torch 2.14.0+cu130,
FlashInfer 0.7.6.post1 built for SM121a). The pinned stack and target model list
are in `docs/roadmap-v72.md`.

## Serving

Serving flags and model support follow vLLM; see the vLLM documentation for
`vllm serve`. Quantized checkpoints need their quantization method named on the
command line (for example `--quantization exl3`).
