#!/bin/bash
# Hy4 serving: vllm-cb:65, TP2, DFly N=5, disk engram, PIECEWISE cudagraphs.
set -e
docker rm -f hy4vllm 2>/dev/null || true
docker run -d --name hy4vllm --gpus all --privileged --ipc=host --network host \
  -v /home/cb/models:/models \
  -v /home/cb/vllm_cache:/root/.cache/vllm \
  -e NCCL_SOCKET_IFNAME=enp1s0f1np1 -e GLOO_SOCKET_IFNAME=enp1s0f1np1 \
  -e NCCL_IB_GID_INDEX=2 -e NCCL_GRAPH_MIXING_SUPPORT=1 \
  -e HY4_DFLY_EAGER_DRAFT=1 \
  -e VLLM_HOST_IP=10.100.40.1 \
  vllm-cb:66 vllm serve /models/Hy4-flash-FP8 \
  --served-model-name hy4 --dtype bfloat16 --max-model-len 600000 \
  --max-num-seqs 4 --max-num-batched-tokens 8192 \
  --tensor-parallel-size 2 --moe-backend triton --linear-backend triton \
  --kv-cache-memory-bytes 10G --gpu-memory-utilization 0.88 \
  --speculative-config '{"method": "dfly", "num_speculative_tokens": 5}' \
  --engram-config '{"disk_offload": true}' \
  --reasoning-parser hy_v4 --tool-call-parser hy_v4 --enable-auto-tool-choice \
  --compilation-config '{"cudagraph_mode":"PIECEWISE","use_breakable_cudagraph":true,"cudagraph_capture_sizes":[1,2,4]}' \
  --port 8320 --host 0.0.0.0 \
  --nnodes 2 --master-addr 10.100.40.1 --master-port 29511 --node-rank 0
