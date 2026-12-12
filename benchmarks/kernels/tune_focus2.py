import argparse, sys
sys.path.insert(0, "/repo/benchmarks/kernels")
import benchmark_moe as bm

CONFIGS = []
for bm_m in (16, 64):
    for bm_n in (64, 128):
        for bm_k in (64, 128):
            for g in (1, 8):
                for w in (4, 8):
                    CONFIGS.append({
                        "BLOCK_SIZE_M": bm_m, "BLOCK_SIZE_N": bm_n, "BLOCK_SIZE_K": bm_k,
                        "GROUP_SIZE_M": g, "num_warps": w, "num_stages": 3,
                    })

def small(use_fp16, block_quant_shape):
    return list(CONFIGS)

# Hy4: 512 routed experts, top-16, MoE intermediate 1536, hidden 3072.
bm.get_configs_compute_bound = small
bm.get_model_params = lambda config: (512, 16, 1536, 3072)
args = argparse.Namespace(
    model="/models/Hy4-flash-FP8", tp_size=2, enable_expert_parallel=False,
    dtype="fp8_w8a8", use_deep_gemm=False, save_dir="/out", seed=0,
    batch_size=list(range(1, 17)), tune=True, trust_remote_code=True, model_prefix=None,
)
bm.main(args)
