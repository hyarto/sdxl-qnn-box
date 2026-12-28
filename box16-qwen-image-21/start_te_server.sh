#!/bin/sh
set -e
for i in $(seq 1 30); do
  if python3 -c "import socket; [socket.create_connection(('127.0.0.1', p), 1).close() for p in (50052,50053,50054)]" 2>/dev/null; then
    break
  fi
  sleep 0.5
done
export GGML_RPC_FORCE_MEM_MB=2800
export GGML_RPC_CPU_OPS=ROPE,GET_ROWS
export SD_KEEP_COMPUTE_WORKSPACE=1
export SD_QWEN3VL_PAD_TOKENS=192
export SD_QWEN3VL_BATCH_SIZE=4
export SD_ASYNC_TE_BACKEND="RPC0&RPC1&RPC2"
export SD_ASYNC_TE_THREADS=8
exec /data/qwen_image_21/bin/sd-server \
  -l 0.0.0.0 --listen-port 18082 -t 8 \
  --diffusion-model /data/qwen_image_21/models/qwen-image-2.1-turbo-Q4_K_M.gguf \
  --llm /data/qwen_image_21/models/Qwen3-VL-8B-Instruct-Q4_K_S.gguf \
  --taesd /data/qwen_image_21/models/taeqi2_1.safetensors \
  --rpc-servers 127.0.0.1:50052,127.0.0.1:50053,127.0.0.1:50054 \
  --backend "diffusion=cpu,te=RPC0&RPC1&RPC2,vae=cpu" \
  --model-args "qwen_image_2_1_prefix_cache=false"
