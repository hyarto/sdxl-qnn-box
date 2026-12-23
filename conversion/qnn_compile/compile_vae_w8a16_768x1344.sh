#!/usr/bin/env bash
# Compile SDXL 768x1344 VAE Decoder to QAIRT 2.53 W8A16 Hexagon HTP v75 context binary.
# Calibrated on 12 real SDXL 768x1344 unscaled latents (NCHW float32).
# Verified on held-out images: 44.20 dB avg PSNR vs PyTorch FP32, 1.21s/img (1.70x faster than FP16), 104 MiB.
set -euo pipefail

source /home/dev/qnnproject/work/animit/env.sh

WORK=/home/dev/qnnproject/work/sdxl/vae_quant_exp
QAIRT_LIB=/home/dev/qnnproject/qairt/2.53.40.261203/lib/x86_64-linux-clang
QAIRT_EXT="${QAIRT_LIB}/libQnnHtpNetRunExtensions.so"
HTP_BACKEND="${QAIRT_LIB}/libQnnHtp.so"
MODEL_DLC_SO="${QAIRT_LIB}/libQnnModelDlc.so"

cd "$WORK"

cat > "$WORK/htp_vae_w8a16.json" <<'EOF'
{
  "graphs": [
    {
      "graph_names": ["vae_decoder_768x1344_fp32"],
      "vtcm_mb": 8,
      "O": 3
    }
  ],
  "devices": [
    {
      "soc_id": 57,
      "dsp_arch": "v75",
      "cores": [{"core_id": 0, "perf_profile": "burst", "rpc_control_latency": 100}]
    }
  ]
}
EOF

cat > "$WORK/ext_vae_w8a16.json" <<EOF
{
  "backend_extensions": {
    "shared_library_path": "${QAIRT_EXT}",
    "config_file_path": "${WORK}/htp_vae_w8a16.json"
  }
}
EOF

qairt-converter \
  --input_network "$WORK/vae_decoder_768x1344.onnx" \
  --output_path "$WORK/vae_decoder_768x1344_fp32.dlc"

qairt-quantizer \
  --input_dlc "$WORK/vae_decoder_768x1344_fp32.dlc" \
  --input_list "$WORK/calib_list_nchw.txt" \
  --output_dlc "$WORK/vae_decoder_768x1344_w8a16.dlc" \
  --act_bitwidth 16 \
  --weights_bitwidth 8 \
  --bias_bitwidth 32 \
  --use_per_channel_quantization

qnn-context-binary-generator \
  --backend "$HTP_BACKEND" \
  --model "$MODEL_DLC_SO" \
  --dlc_path "$WORK/vae_decoder_768x1344_w8a16.dlc" \
  --output_dir "$WORK" \
  --binary_file vae_decoder_w8a16 \
  --config_file "$WORK/ext_vae_w8a16.json"

ls -lh "$WORK/vae_decoder_w8a16.bin"
