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

mkdir -p "$OUT_ROOT"
cd "$OUT_ROOT"

cp /home/dev/qnnproject/work/sdxl/qnn_512x256/io_vae.yaml "$OUT_ROOT/io_vae.yaml"
cp /home/dev/qnnproject/work/sdxl/qnn_dmd2_1024/io_unet.yaml "$OUT_ROOT/io_unet.yaml"

make_htp_cfg() {
  local cfg_prefix="$1"
  local graph_name="$2"
  cat > "$OUT_ROOT/htp_${cfg_prefix}.json" <<EOF
{
  "graphs": [
    {
      "graph_names": ["${graph_name}"],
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
  cat > "$OUT_ROOT/ext_${cfg_prefix}.json" <<EOF
{
  "backend_extensions": {
    "shared_library_path": "${QAIRT_EXT}",
    "config_file_path": "${OUT_ROOT}/htp_${cfg_prefix}.json"
  }
}
EOF
}

echo "=== [1/3] Compiling shared VAE Decoder 768x1344 (FP16) ==="
make_htp_cfg "vae_decoder_768x1344" "vae_decoder_768x1344"
qairt-converter \
  --input_network "$ONNX_ROOT/vae_decoder/vae_decoder_768x1344.onnx" \
  --output_path "$OUT_ROOT/vae_decoder_768x1344.dlc" \
  --float_bitwidth 16 \
  --config "$OUT_ROOT/io_vae.yaml"
qnn-context-binary-generator \
  --backend "$HTP_BACKEND" \
  --model "$MODEL_DLC_SO" \
  --dlc_path "$OUT_ROOT/vae_decoder_768x1344.dlc" \
  --output_dir "$OUT_ROOT" \
  --binary_file vae_decoder_768x1344 \
  --config_file "$OUT_ROOT/ext_vae_decoder_768x1344.json"
mv "$OUT_ROOT/vae_decoder_768x1344.bin" "$OUT_ROOT/vae_decoder.bin"
ls -lh "$OUT_ROOT/vae_decoder.bin"
rm -f "$OUT_ROOT/vae_decoder_768x1344.dlc"

compile_unet() {
  local label="$1"
  local onnx_path="$2"
  local base_name="$3"
  local out_bin="$4"
  echo "=== ${label} ==="
  make_htp_cfg "$base_name" "${base_name}_fp32"
  qairt-converter \
    --input_network "$onnx_path" \
    --output_path "$OUT_ROOT/${base_name}_fp32.dlc" \
    --config "$OUT_ROOT/io_unet.yaml"
  qairt-quantizer \
    --input_dlc "$OUT_ROOT/${base_name}_fp32.dlc" \
    --input_list "$CALIB_LIST" \
    --output_dlc "$OUT_ROOT/${base_name}_w8a16.dlc" \
    --act_bitwidth 16 \
    --weights_bitwidth 8 \
    --bias_bitwidth 8
  rm -f "$OUT_ROOT/${base_name}_fp32.dlc"
  qnn-context-binary-generator \
    --backend "$HTP_BACKEND" \
    --model "$MODEL_DLC_SO" \
    --dlc_path "$OUT_ROOT/${base_name}_w8a16.dlc" \
    --output_dir "$OUT_ROOT" \
    --binary_file "${base_name}" \
    --config_file "$OUT_ROOT/ext_${base_name}.json"
  mv "$OUT_ROOT/${base_name}.bin" "$OUT_ROOT/${out_bin}"
  ls -lh "$OUT_ROOT/${out_bin}"
  rm -f "$OUT_ROOT/${base_name}_w8a16.dlc"
}

compile_unet "[2/3] Compiling DMD2 4-step UNet 768x1344 (W8A16)" \
  "$ONNX_ROOT/dmd2_unet/unet_dmd2_768x1344.onnx" \
  "unet_dmd2_768x1344" \
  "unet_dmd2_768x1344.bin"

compile_unet "[3/3] Compiling IntoRealism v10 UNet 768x1344 (W8A16)" \
  "$ONNX_ROOT/v10_unet/unet_v10_768x1344.onnx" \
  "unet_v10_768x1344" \
  "unet_v10_768x1344.bin"

echo "=== COMPILE ALL DONE ==="
ls -lh "$OUT_ROOT"/*.bin
df -h /home/dev
