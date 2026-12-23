#!/bin/sh
export LD_LIBRARY_PATH=/data/sdxl_vae/lib
export ADSP_LIBRARY_PATH="/data/sdxl_vae/lib;/usr/lib/rfsa/adsp"
export LOCALDREAM_SDXL_VAE_ONLY=1
export LOCALDREAM_SDXL_W=768
export LOCALDREAM_SDXL_H=1344
export LOCALDREAM_SDXL_SPILL_FILL_BYTES=0
echo "[start_sdxl_vae] launching resident VAE_ONLY W8A16 768x1344 on :18083"
exec /data/sdxl_vae/bin/stable_diffusion_core \
  --type sdxl \
  --model_dir /data/sdxl_vae/model \
  --lib_dir /data/sdxl_vae/lib \
  --no_img2img \
  --listen_all \
  --port 18083
