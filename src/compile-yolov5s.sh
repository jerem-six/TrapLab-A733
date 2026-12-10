#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
vendor="$root/awnpu_model_zoo-v0.9.0-20260116-83a67d4b"
source_model=${TRAPLAB_ONNX_SOURCE:-"$vendor/examples/yolov5/convert_model/yolov5s_rt.onnx"}
dataset="$vendor/examples/dataset/coco_12/dataset.txt"
name=yolov5s_rt
work=${TRAPLAB_EXPORT_WORK:-$(mktemp -d "$root/export-XXXXXXXX")}
cd "$work"
printf 'Working directory: %s\n' "$work"

: "${ACUITY_PATH:?ACUITY_PATH must point to Pegasus inside the A733 image}"
: "${VIV_SDK:?VIV_SDK must point to the Vivante SDK inside the A733 image}"
if [[ -x "$ACUITY_PATH/pegasus" ]]; then
    pegasus=("$ACUITY_PATH/pegasus")
else
    pegasus=(python3 "$ACUITY_PATH/pegasus.py")
fi

if [[ -z ${TRAPLAB_EXPORT_WORK:-} ]]; then
sha256sum "$source_model" "$dataset"
"${pegasus[@]}" import onnx --model "$source_model" \
    --output-model "$name.json" --output-data "$name.data"
"${pegasus[@]}" generate inputmeta --model "$name.json" --separated-database \
    --input-meta-output "${name}_inputmeta.yml"
"${pegasus[@]}" generate postprocess-file --model "$name.json" \
    --postprocess-file-output "${name}_postprocess_file.yml"

python3 - "$vendor/examples/yolov5/convert_model/config_yml.py" "$dataset" <<'PY'
from pathlib import Path
import os
import sys

source, dataset = sys.argv[1:]
manifest = Path(dataset)
files = [(manifest.parent / name).resolve() for name in manifest.read_text().splitlines() if name.strip()]
if len(files) < 12 or not all(file.is_file() for file in files):
    raise SystemExit('vendor calibration inputs are missing')
concrete_manifest = Path('calibration.txt').resolve()
concrete_manifest.write_text(''.join(f'{file}\n' for file in files))
config = Path(source).read_text()
old = "DATASET = '../../dataset/coco_12/dataset.txt'"
if config.count(old) != 1:
    raise SystemExit('unexpected vendor calibration configuration')
if os.environ.get('TRAPLAB_DIRECT_INPUT') == '1':
    old_preprocess = 'ADD_PREPROC_NODE = True'
    if config.count(old_preprocess) != 1:
        raise SystemExit('unexpected vendor input preprocessing configuration')
    config = config.replace(old_preprocess, 'ADD_PREPROC_NODE = False')
Path('config_yml.py').write_text(config.replace(old, f'DATASET = {str(concrete_manifest)!r}'))
PY
python3 config_yml.py "$name"

"${pegasus[@]}" quantize --model "$name.json" --model-data "$name.data" \
    --device CPU --with-input-meta "${name}_inputmeta.yml" --iterations 12 --rebuild \
    --model-quantize "${name}_uint8.quantize" --quantizer asymmetric_affine --qtype uint8
fi

python3 - "${name}_postprocess_file.yml" <<'PY'
import re
import sys
from pathlib import Path

fp32_config = Path(sys.argv[1]).read_text()
quantized_config, count = re.subn(r'(?m)^(\s*add_postproc_node:\s*)true\s*$', r'\1false', fp32_config)
if count == 0:
    raise SystemExit('vendor postprocessing configuration did not enable float conversion')
Path('postprocess-quantized.yml').write_text(quantized_config)
PY

export_nbg() {
    local output=$1 config=$2
    local generate_path="./wksp/$output"
    "${pegasus[@]}" export ovxlib --pack-nbg-unify \
        --optimize VIP9000NANODI_PLUS_PID0X1000003B --viv-sdk "$VIV_SDK" \
        --model "$name.json" --model-data "$name.data" --dtype quantized \
        --model-quantize "${name}_uint8.quantize" --target-ide-project linux64 \
        --with-input-meta "${name}_inputmeta.yml" --postprocess-file "$config" \
        --output-path "$generate_path/$output"
    test -s "${generate_path}_nbg_unify/network_binary.nb"
    cp "${generate_path}_nbg_unify/network_binary.nb" "$output.nb"
    sha256sum "$output.nb"
}

if [[ -z ${TRAPLAB_EXPORT_WORK:-} && ${TRAPLAB_QUANT_OUTPUT_ONLY:-0} != 1 ]]; then
    export_nbg yolov5s-fp32-outputs "${name}_postprocess_file.yml"
fi
export_nbg yolov5s-quantized-outputs postprocess-quantized.yml
