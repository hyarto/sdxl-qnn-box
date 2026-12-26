#!/bin/sh
set -e
for p in $(ps | grep -E "ggml-rpc-server" | grep -v grep | awk '{print $1}'); do
  kill -9 "$p" 2>/dev/null || true
done
sleep 0.5
PIDS=""
for port in 50052 50053 50054; do
  GGML_HEXAGON_MBUF=2G GGML_HEXAGON_OPFUSION=0 GGML_HEXAGON_OPFILTER=ROPE \
    /data/local/tmp/llama-htp/run-llama.sh ggml-rpc-server -H 127.0.0.1 -p "$port" -d HTP0 &
  PIDS="$PIDS $!"
done
trap 'for pid in $PIDS; do kill "$pid" 2>/dev/null || true; done; exit 0' TERM INT
wait
