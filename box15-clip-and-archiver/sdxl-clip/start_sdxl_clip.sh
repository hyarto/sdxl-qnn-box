#!/bin/sh
export LOCALDREAM_SDXL_CLIP_ONLY=1
export LOCALDREAM_CLIP_THREADS=6
exec /data/sdxl_clip/bin/stable_diffusion_core \
  --type sdxl \
  --model_dir /data/sdxl_clip/model \
  --no_img2img \
  --listen_all \
  --port 18082
