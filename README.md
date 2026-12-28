# cb-vllm-dual-dgx

This is a custom fork of vLLM with a focus on stable and performant serving for single or dual-node Nvidia DGX Spark systems. We are continually adding support for models we use and updating to the latest version of vLLM as a base. We've updated our setup so each model added is a plugin to ensure we have minimal issues with clashing between formats.

Please feel free to send issues, requests, or feedback as I appreciate any help I can get making this as solid as it can be.

## Validated

Models:
- GLM 5.3 Flash
- Qwen 3.8 Flash Next
- Ernie 5.5 Flash
- Ling 3.2 Air
- Hy4 Flash
- LFM 3 VL
- Mistral NemoChonk 5 Nano and Flash

Quantization formats:
- EXL3 quants
- NVIDIA FP4 Local
- Standard vLLM supported quants (MXFP4, NVFP4, FP8, etc.)

Features:
- Host-pinned KV cache option for integrated-memory GPUs
- DGX Spark (GB10) kernel selection and large-GEMM splitting

## In development

New model support, quantization formats and features land in the `dev` branch
continuously; `main` only moves when a release is cut.

## Branches

| Branch | Purpose |
| --- | --- |
| `main` | Current release (Release 12) |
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
