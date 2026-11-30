#!/bin/bash
# Ling on the frozen single image (vllm-cb:65 + EXL3 ext). Single node, port 8330.
set -e
docker rm -f ling65 2>/dev/null || true
docker run -d --name ling66 --gpus all --privileged --ipc=host --network host \
  -v /home/cb/models:/models \
  -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 -e VLLM_EXL3_ALLOW_GRAPHS=1 \
  -e VLLM_EXL3_EXT_PATH=/usr/local/lib/python3.12/dist-packages \
  vllm-cb:66 vllm serve /models/Ling-3.2-air-5bpw-vl \
  --served-model-name ling --quantization exl3 --trust-remote-code \
  --language-model-only --max-model-len 524288 --port 8330 \
  --kv-cache-memory-bytes 8535875652 --max-num-seqs 3 \
  --max-num-batched-tokens 4096 \
  --enable-auto-tool-choice --tool-call-parser ling3 \
  -cc '{"cudagraph_capture_sizes":[1]}' \
  --hf-overrides '{"text_config":{"rope_scaling":{"rope_type":"yarn","factor":2.0,"original_max_position_embeddings":262144}}}'
