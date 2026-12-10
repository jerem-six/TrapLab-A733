"""Verify the recorded benchmark evidence without running inference."""

import argparse
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def run(name, expected_inputs):
    folder = ROOT / "evidence" / name
    manifest = read_json(folder / "manifest.json")
    require(manifest["returncode"] == 0, f"{name} did not complete")
    require(manifest["inputs"] == expected_inputs, f"{name} input hashes differ")
    with (folder / "telemetry.jsonl").open(encoding="utf-8") as stream:
        samples = [json.loads(line) for line in stream]
    require({row["npu"]["cur_freq"] for row in samples} == {"1008000000"},
            f"{name} clock samples differ")
    lines = (folder / "results.txt").read_text(encoding="utf-8").splitlines()
    result = dict(word.split("=", 1) for word in lines[-1].split())
    count, ms = int(result["frames"]), float(result["wall_ms"])
    require(count == int(result["dispatches"]) * int(result["batch_size"]),
            f"{name} frame count disagrees with dispatch count")
    fps = 1000 * count / ms
    require(math.isclose(fps, float(result["FPS"]), rel_tol=1e-8), f"{name} FPS disagrees")
    return manifest, result, fps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, help="check regenerated RGB tensors")
    parser.add_argument("--stock", type=Path, help="check stock model")
    parser.add_argument("--optimized", type=Path, help="check optimized model")
    parser.add_argument("--onnx", type=Path, help="check source ONNX")
    parser.add_argument("--runner", type=Path, help="check rebuilt runner")
    args = parser.parse_args()
    hashes = read_json(ROOT / "hashes.json")
    inputs = hashes["input_tensors"]
    require(len(inputs) == len(set(inputs.values())) == 88, "Expected 88 distinct inputs")
    fixtures = read_json(ROOT / "fixtures/stream-manifest.json")
    require({r["file"]: r["sha256"] for r in fixtures} == inputs, "Fixture manifest differs")
    require(sha256(ROOT / "src/direct-runner.cpp") == hashes["shared_runner_source"],
            "Runner source hash differs")
    stock, stock_result, stock_fps = run("stock", inputs)
    opt, opt_result, opt_fps = run("optimized", inputs)
    require(stock_result["frames"] == opt_result["frames"] == "38000", "Frame count differs")
    require(stock_result["mode"] == opt_result["mode"] == "stream-pipeline", "Stream mode differs")
    require(stock["command"][:2] == opt["command"][:2]
            and stock["command"][3:4] == opt["command"][3:4]
            and stock["command"][5:] == opt["command"][5:] == ["1", "38000", "stream"],
            "Runner/fixtures/batch parameters differ")
    require(stock["environment"] == opt["environment"], "Run environment differs")
    require(stock["start"]["npu"] == opt["start"]["npu"], "NPU setup differs")
    shared = {"direct-runner", "/opt/yolov5/lib/libVIPhal.so", "/opt/yolov5/lib/libNBGlinker.so"}
    require(all(stock["sha256"][key] == opt["sha256"][key] for key in shared), "Runner or libraries differ")
    require(stock["sha256"]["direct-runner"] == hashes["shared_runner_binary"], "Runner hash differs")
    for manifest, key in [(stock, "stock_nbg"), (opt, "optimized_nbg")]:
        model_name = Path(manifest["command"][2]).name
        recorded = [digest for path, digest in manifest["sha256"].items() if Path(path).name == model_name]
        require(recorded == [hashes[key]], f"{key} hash differs")
    for i in range(1, 4):
        _, result, _ = run(f"optimized-repeat-{i}", inputs)
        require(result["frames"] == "1500", f"Repeat {i} frame count differs")
    summary = read_json(ROOT / "evidence/detections/summary.json")
    for mode in ("strict", "relaxed"):
        rows = read_json(ROOT / f"evidence/detections/stock-vs-direct-{mode}.json")["results"].values()
        for field, value in (
            ("matched", sum(row["matched"] for row in rows)),
            ("stock_only", sum(row["reference"] - row["matched"] for row in rows)),
            ("optimized_only", sum(row["candidate"] - row["matched"] for row in rows)),
            ("images_passing", sum(row["pass"] for row in rows)),
        ):
            require(summary[mode][field] == value, f"{mode} {field} differs")
    if args.fixtures:
        require(all(sha256(args.fixtures / name) == digest for name, digest in inputs.items()),
                "Regenerated input tensor differs")
    for file, key in [(args.stock, "stock_nbg"), (args.optimized, "optimized_nbg"),
                      (args.onnx, "source_onnx"), (args.runner, "shared_runner_binary")]:
        if file:
            require(sha256(file) == hashes[key], f"{key} file differs")
    print(f"Stock {stock_fps:.8f} FPS | V35 {opt_fps:.8f} FPS")
    print(f"Throughput increase {(opt_fps / stock_fps - 1) * 100:.6f}%")


if __name__ == "__main__":
    main()
