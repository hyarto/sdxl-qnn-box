#!/usr/bin/env bash
set -euo pipefail

source /home/dev/qnnproject/work/animit/env.sh

ONNX_ROOT=/home/dev/qnnproject/work/sdxl/onnx_768x1344
OUT_ROOT=/home/dev/qnnproject/work/sdxl/qnn_768x1344
QAIRT_LIB=/home/dev/qnnproject/qairt/2.53.40.261203/lib/x86_64-linux-clang
HTP_BACKEND="${QAIRT_LIB}/libQnnHtp.so"
MODEL_DLC_SO="${QAIRT_LIB}/libQnnModelDlc.so"
CALIB_LIST="$ONNX_ROOT/calib/input_list.txt"

BASE="$1"
ONNX_PATH="$2"
cd "$OUT_ROOT"

echo "=== Compiling ${BASE} (W8A16, bias32, per-channel, native-inputs) ==="
qairt-converter \
  --input_network "$ONNX_PATH" \
  --output_path "$OUT_ROOT/${BASE}_fp32.dlc" \
  --config "$OUT_ROOT/io_unet.yaml"
qairt-quantizer \
  --input_dlc "$OUT_ROOT/${BASE}_fp32.dlc" \
  --input_list "$CALIB_LIST" \
  --output_dlc "$OUT_ROOT/${BASE}_w8a16.dlc" \
  --act_bitwidth 16 \
  --weights_bitwidth 8 \
  --bias_bitwidth 32 \
  --use_per_channel_quantization \
  --use_native_input_files
rm -f "$OUT_ROOT/${BASE}_fp32.dlc"
qnn-context-binary-generator \
  --backend "$HTP_BACKEND" \
  --model "$MODEL_DLC_SO" \
  --dlc_path "$OUT_ROOT/${BASE}_w8a16.dlc" \
  --output_dir "$OUT_ROOT" \
  --binary_file "${BASE}" \
  --config_file "$OUT_ROOT/ext_${BASE}.json"
rm -f "$OUT_ROOT/${BASE}_w8a16.dlc"

echo "=== Metadata check: ${BASE}.bin ==="
qnn-context-binary-utility --context_binary "$OUT_ROOT/${BASE}.bin" --json_file "/tmp/${BASE}_meta.json" >/dev/null 2>&1
python3 -c "
import json
d = json.load(open('/tmp/${BASE}_meta.json'))
g = d['info']['graphs'][0]['info']
for k in ('graphInputs', 'graphOutputs'):
    for t in g[k]:
        ti = t['info']
        if ti['name'] in ('sample', 'timestamp', 'output', 'time_ids'):
            print(' ', k, ti['name'], ti['dimensions'], ti['dataType'], ti['quantizeParams'])
"
ls -lh "$OUT_ROOT/${BASE}.bin"
echo "=== DONE ${BASE} ==="
