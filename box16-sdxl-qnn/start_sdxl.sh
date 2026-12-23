#!/bin/sh
if [ -f /overlay/swapfile ]; then
  swapon /overlay/swapfile 2>/dev/null || true
fi
ACTIVE_FILE="/data/sdxl_qnn/active_model"
MODEL_ID="dmd2_sdxl_4step_1024"
if [ -f "$ACTIVE_FILE" ]; then
  CAND="$(tr -d ' \t\r\n' < "$ACTIVE_FILE")"
  if [ -n "$CAND" ] && [ -f "/data/sdxl_qnn/models/$CAND/unet.bin" ]; then
    MODEL_ID="$CAND"
  fi
fi
MODEL_DIR="/data/sdxl_qnn/models/$MODEL_ID"
if [ ! -f "$MODEL_DIR/unet.bin" ]; then
  MODEL_ID="dmd2_sdxl_4step_1024"
  MODEL_DIR="/data/sdxl_qnn/models/$MODEL_ID"
fi

unset LOCALDREAM_SDXL_W
unset LOCALDREAM_SDXL_H
unset LOCALDREAM_SDXL_SPILL_FILL_BYTES
unset LOCALDREAM_SDXL_NO_VAE
if [ -f "$MODEL_DIR/model_size.env" ]; then
  set -a
  . "$MODEL_DIR/model_size.env"
  set +a
fi

EXTRA_ARGS=""
if [ ! -f "$MODEL_DIR/vae_encoder.bin" ]; then
  EXTRA_ARGS="--no_img2img"
fi

export LD_LIBRARY_PATH=/data/sdxl_qnn/lib
export ADSP_LIBRARY_PATH="/data/sdxl_qnn/lib;/usr/lib/rfsa/adsp"
export LOCALDREAM_SDXL_NO_CLIP=1
echo "[start_sdxl] launching resident NO_CLIP model=$MODEL_ID W=${LOCALDREAM_SDXL_W:-1024} H=${LOCALDREAM_SDXL_H:-1024} NO_VAE=${LOCALDREAM_SDXL_NO_VAE:-0} SPILL=${LOCALDREAM_SDXL_SPILL_FILL_BYTES:-default} extra='$EXTRA_ARGS'"
exec /data/sdxl_qnn/bin/stable_diffusion_core \
  --type sdxl \
  --model_dir "$MODEL_DIR" \
  --lib_dir /data/sdxl_qnn/lib \
  --port 18081 \
  $EXTRA_ARGS
