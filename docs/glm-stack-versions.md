# GLM-Steam v72 stack — pinned versions

Verified 2026-12-14. Everything here is the working reference for GLM-Steam (GLM 5.9)
on vllm-cb:v72 (vLLM 0.35.1.dev, node-1/node-2, TP2).

| Component | Pin | Notes |
|---|---|---|
| vLLM | our fork v72-prs `7c180cc` (v0.35.1.dev10+g7c180cc04) | image base |
| vllm-exl3 plugin | upstream main `053c634` (0.5.0 dev line) | unmodified upstream; file in `docker/plugins/vllm_exl3/exl3.py` must stay identical to that commit |
| exllamav3 extension | **vcruz305/exllamav3 fork @ `e43b074096a206a651f18107ee5eb025eb40beb2` (v1.6.1.post1, 2026-10-23)** | Aligns with vllm-exl3 main 053c634 (2026-10-24): uniform `exl3_moe` arity 35, `exl3_moe_mixedk` arity 37 with k_max + expert_order, and the clamped SwiGLU-OAI (act 3) batched instantiation. NOT turboderp upstream (1.7.x ABI changed; 1.4.9 lacks fork fixes). NOT 329e051 (v1.5.0: missing k_max/expert_order and act3 instantiations). NOT fork commits after 2026-11-21 / master 1.6.7.post1 (act_limit2 added -> arity 36/38, incompatible with plugin 0.5.0). aarch64 patch applied and verified. |
| exllamav3 wheel | `exllamav3-1.6.1.post1-cp312-cp312-linux_aarch64.whl` sha256 `899edee548a8ac70413c0fcd0d2c5cb7b174f3b88019a40cc95a4d8a68a64744` | built in vllm-cb:v72 with `python3 -m pip wheel . --no-deps --no-build-isolation` |
| vllm_exl3_c (plugin native ext) | rebuilt from vllm-exl3 `053c634` with exllamav3 **e43 headers** installed | `setup.py` compiles `csrc/*.cu` against `exllamav3/exllamav3_ext` headers at build time; must match the runtime e43 package, not the stock 1.7.4 wheel |
| torch | 2.14.0+cu130 | image |
| GLM plugin | `docker/plugins/vllm_glm5next_fix/` (this repo) | GLM-Steam load fixes: dense shard split, ledger coverage, vision/MTP EXL3 coverage, ReplicatedLinear TP1 |
| checkpoint | `models/GLM-Steam-vllm-fused` (fused repack of GLM-Steam-320B-A18B-v2-4.10bpw-h6-sc-exl3) | experts K3/K4/K5 mul1 by layer (uniform within layer), dense attention/shared/MLP K8 mul1, vision + lm_head K6 mul1 |

## Serving flags (GLM-Steam)

- TP2 across node-1 (head) / node-2 (worker)
- `--max-num-batched-tokens 4096`, `--max-num-seqs 3` (k=5 MTP needs 4096 scheduled-token budget)
- MTP k=5 (checkpoint trained on 5/7; do NOT use k=2)
- `--skip-mm-profiling`, `--limit-mm-per-prompt '{"image":1,"video":0}'` (images only; stops encoder OOM)
- vision tower is quantized EXL3 in this pack

## Known answers

- exl3_moe arg/ABI failures: wrong exllamav3 build (upstream 1.7.4). Pin fork e43b074.
- Fused conv1d TP layout: the pack stores one `self_attn.conv1d.weight` with rows `q_full | k_full | v_full`; vLLM's fused-load fallback TP-slices the whole tensor contiguously, corrupting q/k/v channels at TP2. GLM plugin `_patch_fused_conv1d_loader` splits per q/k/v then TP-slices.
- EP prescan offset on TP-only runs: `Exl3MoEMethod.create_weights` sets `layer.starting_expert_offset = ep.rank * num_experts` even when `use_ep` is false (all experts replicated, TP splits intermediate). Rank 1 then looks for experts 288..575 and misses the whole checkpoint, forcing staging fallback (slow load). Plugin `_patch_exl3_prescan_offset` pins offset 0 when `use_ep` is false.
- Mixed physical K vs config bits: `vllm_exl3.physical_k_compat` updates `layer._exl3_k` to the physical trellis K for uniform layers but leaves `layer._exl3_k_tuple` at config bits; fused MoE dispatch prefers the tuple, so K3/K5 layers ran with K=4 (gibberish + OOB on K3). GLM plugin `_patch_exl3_physical_k_tuple` syncs the tuple from the physical K at the fused apply seam.
- Illegal memory access in exl3_moe / coop_autotune on sm_121: fork fixes carry the ticket-scheduler closure; upstream builds lack them.
- KPOOL tail OOB: already fixed in vLLM 0.35 (positions passed in mamba_hybrid.py; in-place slot mapping).
- Specialized decode: inactive for EXL3/TP2 (requires block-FP8, TP4).
