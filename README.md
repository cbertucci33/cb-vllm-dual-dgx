# cb-vllm-dual-dgx

A vLLM build for two-node DGX-class systems, based on vLLM 0.34.

## Validated

Models:

- Ling 3.2 Air (single noode)
- Hy4 Flash
- Qwen 3.8 Flash Next (single node)
- LFM 3 Omni

Quantization formats:

- EXL3 quants
- NVIDIA FP4 Local quants

Features:

- PLE (engram) table offload

## In development

We are currently validating Ernie 5.5 Flash, a custom Ling 3.2 Air Engram build,
and other models. New model support, quantization formats and features land in
the `dev` branch continuously; `main` only moves when a release is cut.

## Branches

| Branch | Purpose |
| --- | --- |
| `main` | Current release (Release 10) |
| `dev` | Ongoing work |
| `release-9` | Previous release, archived |

## Dependencies

`requirements/release.lock` records the exact versions the release was
validated against. Install them with:

```bash
pip install -r requirements/release.lock
```

The files under `requirements/` carry the range constraints vLLM itself
declares; the lock file is the tested set for this release.

## Serving

Serving flags and model support follow vLLM; see the vLLM documentation for
`vllm serve`. Quantized checkpoints need their quantization method named on the
command line (for example `--quantization exl3`).
