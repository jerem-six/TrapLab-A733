# Reproduction

## Hardware and software

| Item | Recorded configuration |
| --- | --- |
| Test device | Operator-identified Orange Pi Zero 3W, Allwinner A733. The board reports device-tree model `sun60iw2` and compatible strings `xunlong,orangepi-4-pro` and `arm,sun60iw2p1`. The compatible string alone does not establish the physical SKU. |
| CPU and memory | AArch64, six Cortex-A55 and two Cortex-A76 cores, 12,164,404 KiB kernel-reported RAM |
| OS and kernel | Orange Pi 1.0.2 Trixie, Debian 13.6, Linux 6.6.98-sun60iw2. Read-only inventory checked after the runs. |
| NPU driver and runtime | VIPLite 2.0.3.2-AW-2024-08-30, as printed by both runs. The VIP hardware target was `VIP9000NANODI_PLUS_PID0X1000003B`. `libVIPhal.so` and `libNBGlinker.so` hashes agree between runs. |
| NPU policy | `performance`, minimum 492 MHz, maximum and target 1008 MHz. Available frequencies 492, 852 and 1008 MHz. All samples in both sustained runs reported 1008 MHz. |
| CPU policies | Policy 0 `ondemand`, policy 6 `schedutil`. Instantaneous CPU frequencies are in telemetry. |
| Thermal | Stock NPU 32.922–54.560°C over 816 samples. Optimized NPU 39.866–53.754°C over 626 samples. Temperature read from `npu_thermal_zone`, roughly once per second. Neither ambient temperature nor cooling hardware configuration was recorded in the timed manifests. |
| Runner build | g++ (Debian 14.2.0-19) 14.2.0, same executable SHA-256 for both runs |

Use matching model and runtime binaries from authorized sources. The exact model, runner, source ONNX and input hashes are in [hashes.json](hashes.json). The runtime library hashes are in the two sustained manifests.

## Obtain and prepare inputs

Acquire the Allwinner model-zoo archive used by Radxa, with extracted root `awnpu_model_zoo-v0.9.0-20260116-83a67d4b`. The stock binary is `examples/yolov5/model/yolov5s_rt_uint8_a733.nb` and was named `radxa-yolov5s-a733.nb` on the device. Treat the hash as authoritative and stop if a download yields another revision. The ONNX is `examples/yolov5/convert_model/yolov5s_rt.onnx`. [Radxa model-zoo download](https://docs.radxa.com/en/cubie/a7s/app-dev/npu-dev/model-zoo/model-zoo-download), [Radxa A733 YOLOv5 workflow](https://docs.radxa.com/en/cubie/a7a/app-dev/npu-dev/model-zoo/yolov5).

Run from the release root with Python 3, NumPy and Pillow. The fixture scripts retain the exact sorted selection, RGB letterbox and translation steps. Pillow's original version was not captured. Verify regenerated tensors against the recorded hashes before a replay.

```bash
python3 src/prepare-eval.py /path/to/allwinner-model-zoo.tar.gz holdout-tensors
python3 src/stream-fixtures.py holdout-tensors stream-fixtures
python3 verify.py --fixtures stream-fixtures
```

[Holdout manifest](fixtures/holdout-manifest.json) gives source archive members and source/tensor hashes. [Stream manifest](fixtures/stream-manifest.json) maps all 88 tensors to those sources and records the horizontal shift from −16, −8, 0 and +16 pixels. The padding byte is 114.

## Compile the optimized NBG

Use the x86-64 `ubuntu-npu:v2.0.10.2` container provided for the A733. The export log records Vivante IDE 5.11.0 `cmdtools`. On the host put the extracted model-zoo directory beside a copy of `src/compile-yolov5s.sh` in a writable working directory, then mount that directory into the vendor image:

```bash
cd /path/to/compiler-workdir
docker run --rm --network none --cap-drop ALL \
  -e TF_NUM_INTRAOP_THREADS=4 -e TF_NUM_INTEROP_THREADS=2 \
  -e TRAPLAB_DIRECT_INPUT=1 -e TRAPLAB_QUANT_OUTPUT_ONLY=1 \
  -v "$PWD:/workspace" -w /workspace ubuntu-npu:v2.0.10.2 \
  bash -ic 'exec bash /workspace/compile-yolov5s.sh'
```

Use the image's `ACUITY_PATH` and `VIV_SDK` environment. The wrapper invokes Pegasus to import ONNX, generate input and output metadata, run 12 CPU calibration iterations with the vendor `coco_12/dataset.txt` manifest using `--rebuild --quantizer asymmetric_affine --qtype uint8`, and export with `--pack-nbg-unify --optimize VIP9000NANODI_PLUS_PID0X1000003B --dtype quantized --target-ide-project linux64`. It sets `add_preproc_node: false` for the model input and `add_postproc_node: false` for all three output heads. The input metadata retains RGB channel order, zero mean, and 0.0039216 scale for all channels. The resulting NBG is `export-*/yolov5s-quantized-outputs.nb`. Compare its hash to the measured artifact. A fresh export was not performed for this package, and byte-identical regeneration has not been tested here.

The shared runner accepts the same prepared interleaved RGB frames for both binaries. On V35 it packs RGB into planar UINT8 on the ARM CPU with NEON inside the timed loop. The NPU preprocessing node is absent in V35, and its stride-8, stride-16 and stride-32 detection heads expose affine UINT8 rather than the stock FP32 outputs. The runner dequantizes the values it reads for host detection. [Compiler evidence](evidence/compile-direct-input.log) and [generated input and output settings](evidence/compiler).

## Build and replay on the AArch64 device

Use the installed VIPLite development headers and the matched runtime at `/opt/yolov5/lib`. Verify the NPU operating point and governor against the manifests before running. The commands do not set clocks.

```bash
g++ -std=c++17 -O3 -Wall -Wextra -Werror src/direct-runner.cpp \
    -L/opt/yolov5/lib -Wl,-rpath-link,/opt/yolov5/lib -lNBGlinker -o direct-runner
python3 src/stream-evidence.py ./direct-runner /path/to/radxa-yolov5s-a733.nb \
    stream-fixtures replay-stock --frames 38000
python3 src/stream-evidence.py ./direct-runner /path/to/yolov5s-quantized-outputs.nb \
    stream-fixtures replay-optimized --frames 38000
python3 src/compare-detections.py replay-stock/detections replay-optimized/detections \
    --iou 0.99 --confidence-delta 0.005
python3 src/compare-detections.py replay-stock/detections replay-optimized/detections \
    --iou 0.50 --confidence-delta 0.25
```

The comparator emits a report and returns nonzero when any input fails full detection agreement. Original device commands and paths are retained in the manifests. Timing logs, detection TSVs and telemetry are verbatim, aside from one container identifier redacted in the separate compile log.
