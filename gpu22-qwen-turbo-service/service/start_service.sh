#!/bin/bash
set -e
DIR=/home/dev/qwen_turbo/service
cd "$DIR"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TURBO_PORT="${TURBO_PORT:-18210}"
export TURBO_AUTOLOAD="${TURBO_AUTOLOAD:-0}"

if [ -f "$DIR/server.pid" ] && kill -0 "$(cat "$DIR/server.pid")" 2>/dev/null; then
  kill "$(cat "$DIR/server.pid")" || true
  sleep 2
fi

nohup /home/dev/qwen/.venv/bin/python -u "$DIR/server.py" </dev/null >"$DIR/server.log" 2>&1 &
echo $! > "$DIR/server.pid"
for i in $(seq 1 30); do
  if curl -sS http://127.0.0.1:${TURBO_PORT}/health >/dev/null 2>&1; then
    echo "SERVICE_UP pid=$(cat "$DIR/server.pid") port=${TURBO_PORT}"
    exit 0
  fi
  sleep 0.5
done
echo "SERVICE_FAILED_TO_START"
cat "$DIR/server.log"
exit 1
