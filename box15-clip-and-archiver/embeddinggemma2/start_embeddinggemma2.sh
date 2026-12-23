#!/bin/sh
cd /data/local/tmp/llama-htp || exit 1
export GGML_HEXAGON_OPFILTER=ROPE
exec ./run-llama.sh llama-server \
  -m /data/local/tmp/models/embeddinggemma-2/embeddinggemma-2-Q8_0.gguf \
  -mm /data/local/tmp/models/embeddinggemma-2/mmproj-embeddinggemma-2-Q8_0.gguf \
  --embeddings --pooling mean \
  -dev HTP0 -ngl 99 --mmproj-device HTP0 --image-max-tokens 140 \
  --host 127.0.0.1 --port 18081 \
  -c 4096 -b 2560 -ub 2560 -np 1 -t 6
