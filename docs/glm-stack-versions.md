# GLM-Steam v72 stack — pinned versions

Verified 2026-12-14. Everything here is the working reference for GLM-Steam (GLM 5.9)
on vllm-cb:v72 (vLLM 0.35.1.dev, node-1/node-2, TP2).

| Component | Pin | Notes |
|---|---|---|
| vLLM | our fork v72-prs `7c180cc` (v0.35.1.dev10+g7c180cc04) | image base |
| vllm-exl3 plugin | upstream main `053c634` (0.5.0 dev line) | unmodified upstream; file in `docker/plugins/vllm_exl3/exl3.py` must stay identical to that commit |
| exllamav3 extension | **vcruz305/exllamav3 fork @ `329e051385505b6ba981138d86a90bffe032c831` (v1.5.0)** | NOT turboderp upstream (1.7.4 ABI changed; 1.4.9 lacks the fork's sm_121 MoE fixes). Plugins arity contract expects this fork's arity 35 `exl3_moe` / `exl3_moe_mixedk`. Fork `master` has since moved to arity 36 (act_limit2) — do not use "or later". aarch64 portability patch already present in this ref. |
| exllamav3 wheel | `exllamav3-1.5.0-cp312-cp312-linux_aarch64.whl` sha256 `e65191ed247f6612327ca4ac0614c810deccfc7762defb8fbbebbe0f95029346` | built in vllm-cb:v72 with `python3 -m pip wheel . --no-deps --no-build-isolation` |
| torch | 2.14.0+cu130 | image |
| GLM plugin | `docker/plugins/vllm_glm5next_fix/` (this repo) | GLM-Steam load fixes: dense shard split, ledger coverage, vision/MTP EXL3 coverage, ReplicatedLinear TP1 |
| checkpoint | `models/GLM-Steam-vllm-fused` (fused repack of GLM-Steam-320B-A18B-v2-4.10bpw-h6-sc-exl3) | K4 experts, dense K5 handled by plugin, vision EXL3 6-bit |

## Serving flags (GLM-Steam)

- TP2 across node-1 (head) / node-2 (worker)
- `--max-num-batched-tokens 4096`, `--max-num-seqs 3` (k=5 MTP needs 4096 scheduled-token budget)
- MTP k=5 (checkpoint trained on 5/7; do NOT use k=2)
- `--skip-mm-profiling`, `--limit-mm-per-prompt '{"image":1,"video":0}'` (images only; stops encoder OOM)
- vision tower is quantized EXL3 in this pack

## Known answers

- exl3_moe arg/ABI failures: wrong exllamav3 build (upstream 1.7.4). Pin fork 329e051.
- Illegal memory access in exl3_moe / coop_autotune on sm_121: fork fixes carry the ticket-scheduler closure; upstream builds lack them.
- KPOOL tail OOB: already fixed in vLLM 0.35 (positions passed in mamba_hybrid.py; in-place slot mapping).
- Specialized decode: inactive for EXL3/TP2 (requires block-FP8, TP4).
