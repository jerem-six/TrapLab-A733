# TrapLab A733 benchmarks

## New: TRiX-72 sustained JPEG-to-JPEG benchmark (Zero 3W, tuned configuration)

**72.5552333 FPS over 24,000 frames (330.78248 s)** on an Orange Pi Zero 3W (Allwinner A733, 12 GB), using **TrapLab-Vision640-S-A733** (640 × 640, 80-class UINT8 planar RGB). This is a separately qualified **full in-memory JPEG-to-JPEG** workload: decode, resize and fused ARM NEON planar preprocessing, fresh NPU inference, detection decoding/NMS, box rendering and JPEG quality-95 encoding. **It is not the same workload or operating point as V35 below.** No camera capture, network transfer, or display output is included.

| TRiX-72 metric | Measured result |
| --- | ---: |
| Sustained full JPEG-to-JPEG throughput | **72.5552333 FPS** |
| Timed frames / wall time | **24,000 / 330.78248 s** |
| P50 / P99 completion interval | **13.903859 / 15.631378 ms** |
| Total JPEG output bytes | 3,028,392,000 |
| Original reference RGB tensors | 32/32 exact |
| Fused planar input equivalence | 32/32 exact |
| Detection TSV reference comparison | 32/32 exact |
| Timed detection comparisons | All passed |
| NPU thermal peak (sampled) | 68.971 °C |
| NPU frequency / rail throughout telemetry | 1188 MHz / 900 mV |

**Operating point:** one A733 NPU core at 1188 MHz, manually verified 900 mV rail; NSI 900 MHz via PLL-DE 1800 MHz → PLL-DE-3X, MBUS 600 MHz, DRAM 510 MHz, NPU read/write QoS 3/3, HPR disabled, active 80 mm fan cooling. The experiment uses a one-shot device tree with DE0 disabled, not the default board configuration. The runner reported VIPLite userspace software version 2.0.3.2-AW-2024-08-30; do not confuse that string with the loaded kernel-module source version.

For context, a prior stock-clock **full JPEG-to-JPEG** reference measured 57.978 FPS on the same board/model family. Against that separate pipeline reference, sustained TRiX-72 throughput is **25.14% higher**; it is **not** a comparison with the V35 tensor-stream benchmark below. The fused runner also completed three later 960-frame bursts and ten 960-frame load/30-second-idle cycles, each over 72 FPS, with no reported correctness or thermal-guard failures. Those are supplemental tests, not a 20-hour inference endurance claim.

**Scope and limitations:** The 24,000-frame endurance qualification passed with exact per-fixture and per-frame detection checks and 1,610 telemetry samples. P50/P99 are **successive frame-completion intervals**, not independent request latency. An earlier endurance attempt was terminated by the 75 °C thermal guard while a paper obstructed the fan; the successful repeat used restored airflow without relaxing the guard. The experimental frequencies/voltage are not vendor-default operating conditions. Results do not establish long-term reliability, real-camera FPS, or accuracy against labeled ground truth.

**Sealed local evidence:** `TRiX-72-v1.0.0.tar.gz` (8,351,737 bytes), SHA-256 `10f94b2cce4d197edd4fcbe5cbd47567f8d1277aa76f7002749158522d61f96e`. The archive was verified locally on the Zero 3W and after transfer to J6. **It is not published in this repository**: the model, runtime binaries, and potentially image-derived artifacts require redistribution review; see [REDISTRIBUTION.md](REDISTRIBUTION.md). The existing V35 evidence and verification paths are unchanged.

---

## Earlier benchmark: V35 tensor-stream inference

On one Orange Pi Zero 3W at 1008 MHz, the stock Radxa YOLOv5s NBG sustained **46.38 FPS** and the TrapLab V35 recompile sustained **60.57 FPS**. Both ran batch-one 640 × 640 streaming inference with the same runner and the same 88 prepared RGB tensors. Throughput increased **30.6%**. The two NBG binaries differ, and accuracy equivalence remains unverified.

| Model | Frames | Wall time | FPS | Mean | p50 | p99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock Radxa NBG | 38,000 | 819.3459 s | 46.37846 | 21.56173 ms | 21.51240 ms | 23.87315 ms |
| V35 direct-input NBG | 38,000 | 627.4041 s | 60.56703 | 16.51063 ms | 16.48551 ms | 18.49468 ms |

The optimized model also measured **60.5665, 60.3522, and 60.6438 FPS** in three independent 1,500-frame repeats. The sustained pair is one run per binary, with the optimized run recorded before the stock run.

## Measurement boundary

The timer starts with prepared 640 × 640 interleaved RGB buffers. It includes dispatch, applicable input packing, accelerator work, host decoding, class-agnostic NMS and the per-frame detection check. It excludes model loading, per-input reference preparation, image decoding and letterboxing, camera capture, display and network transport. The 88 tensors are four translations of each of 22 source images. The same 88 tensors repeat in the same order in both runs. Each timed detection is checked against an untimed result from its own model.

The reported latency percentiles are **successive completion intervals** in an asynchronous stream. They are useful for throughput jitter. They do not represent independent per-image end-to-end latency or NPU-only timing. Raw logs retain five-second progress checkpoints and the reported mean, p50 and p99. The harness did not save the entire completion-interval array.

## Detection agreement

Detections are matched one-to-one within each input and class using a maximum-cardinality assignment. Eligible edges require both the IoU and absolute confidence thresholds. A fixture passes if every stock and optimized detection is paired. Empty outputs on both sides count as agreement. The runner applies a detection confidence cutoff of 0.40 and suppresses boxes at IoU above 0.45. Those runner settings are separate from the cross-model agreement thresholds.

| IoU minimum | Confidence delta maximum | Matched | Stock only | Optimized only | Fully paired inputs |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.99 | 0.005 | 0 | 357 | 375 | 12 / 88 |
| 0.50 | 0.25 | 318 | 39 | 57 | 50 / 88 |

At the 0.50 / 0.25 thresholds, median matched IoU was 0.8718, minimum matched IoU was 0.5970, median absolute confidence difference was 0.0402, and maximum absolute difference was 0.2476. Mean signed confidence change, optimized minus stock, was −0.00228. These statistics describe matched detections only. The strict comparison produced no matched pairs, so its pairwise metrics are undefined. Unmatched detections describe disagreement between outputs. Without ground-truth labels, they cannot establish false positives or false negatives.

The [pair and unmatched-detection table](evidence/detections/pairs-and-unmatched.csv) identifies fixture, class, source row, boxes, scores and pairwise metrics. Row numbers are one-based data rows after the TSV header. Raw [stock detections](evidence/stock/detections) and [optimized detections](evidence/optimized/detections) are included. The [strict](evidence/detections/stock-vs-direct-strict.json) and [relaxed](evidence/detections/stock-vs-direct-relaxed.json) reports preserve the original per-input results.

## What the comparison supports

The measured gain is for the complete recompiled inference path. The experiment changed the NBG, input path, and output representation together, so it does not isolate the contribution of one change. The stock model stayed below 55 FPS. The results describe this board, these binaries and this fixture mix. Starting temperatures differed and ambient conditions were not instrumented. The workload was not a labeled accuracy or mAP benchmark.

- [Hardware, software, build and reproduction](REPRODUCE.md)
- [Hashes for the model binaries, source ONNX, runner and all 88 inputs](hashes.json)
- [Raw stock logs](evidence/stock) and [raw optimized logs](evidence/optimized)
- [Redistribution and licensing](REDISTRIBUTION.md)
- [Verify the saved evidence offline](verify.py)

## License

The [MIT License](LICENSE) covers original code and documentation owned by TrapLab. Third-party models, weights, SDKs, runtime libraries, datasets, and vendor-derived materials are excluded from the grant. Applicable upstream terms and notices continue to govern those materials. See [REDISTRIBUTION.md](REDISTRIBUTION.md) for details.
