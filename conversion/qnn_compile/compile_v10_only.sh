#!/usr/bin/env bash
set -euo pipefail

source /home/dev/qnnproject/work/animit/env.sh

ONNX_ROOT=/home/dev/qnnproject/work/sdxl/onnx_768x1344
OUT_ROOT=/home/dev/qnnproject/work/sdxl/qnn_768x1344
QAIRT_LIB=/home/dev/qnnproject/qairt/2.53.40.261203/lib/x86_64-linux-clang
QAIRT_EXT="${QAIRT_LIB}/libQnnHtpNetRunExtensions.so"
HTP_BACKEND="${QAIRT_LIB}/libQnnHtp.so"
MODEL_DLC_SO="${QAIRT_LIB}/libQnnModelDlc.so"
CALIB_LIST="$ONNX_ROOT/calib/input_list.txt"

cd "$OUT_ROOT"
rm -f "$OUT_ROOT/unet_dmd2_768x1344_w8a16.dlc" "$OUT_ROOT/unet_dmd2_768x1344_fp32.dlc"

echo "=== Already built ==="
ls -lh "$OUT_ROOT/vae_decoder.bin" "$OUT_ROOT/unet_dmd2_768x1344.bin"

echo "=== [3/3] Compiling IntoRealism v10 UNet 768x1344 (W8A16) ==="
cat > "$OUT_ROOT/htp_unet_v10_768x1344.json" <<EOF
{
  "graphs": [
    {
      "graph_names": ["unet_v10_768x1344_fp32"],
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
cat > "$OUT_ROOT/ext_unet_v10_768x1344.json" <<EOF
{
  "backend_extensions": {
    "shared_library_path": "${QAIRT_EXT}",
    "config_file_path": "${OUT_ROOT}/htp_unet_v10_768x1344.json"
  }
}
EOF

qairt-converter \
  --input_network "$ONNX_ROOT/v10_unet/unet_v10_768x1344.onnx" \
  --output_path "$OUT_ROOT/unet_v10_768x1344_fp32.dlc" \
  --config "$OUT_ROOT/io_unet.yaml"
qairt-quantizer \
  --input_dlc "$OUT_ROOT/unet_v10_768x1344_fp32.dlc" \
  --input_list "$CALIB_LIST" \
  --output_dlc "$OUT_ROOT/unet_v10_768x1344_w8a16.dlc" \
  --act_bitwidth 16 \
  --weights_bitwidth 8 \
  --bias_bitwidth 8
rm -f "$OUT_ROOT/unet_v10_768x1344_fp32.dlc"
qnn-context-binary-generator \
  --backend "$HTP_BACKEND" \
  --model "$MODEL_DLC_SO" \
  --dlc_path "$OUT_ROOT/unet_v10_768x1344_w8a16.dlc" \
  --output_dir "$OUT_ROOT" \
  --binary_file "unet_v10_768x1344" \
  --config_file "$OUT_ROOT/ext_unet_v10_768x1344.json"
rm -f "$OUT_ROOT/unet_v10_768x1344_w8a16.dlc"

echo "=== COMPILE ALL DONE ==="
ls -lh "$OUT_ROOT"/*.bin
df -h /home/dev
