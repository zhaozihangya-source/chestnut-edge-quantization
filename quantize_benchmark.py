"""
Quantize a trained YOLO chestnut-detection model for edge deployment.

Pipeline: PyTorch .pt  ->  ONNX (FP32)  ->  ONNX (INT8 dynamic quantization)
Then benchmark on-device size and CPU latency, FP32 vs INT8.

Usage:
    python quantize_benchmark.py --weights /path/to/best.pt
"""
import argparse
import os
import shutil
import time

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")


def size_mb(path: str) -> float:
    return os.path.getsize(path) / 1e6


def bench_latency(onnx_path: str, runs: int = 30, imgsz: int = 640) -> float:
    """Average single-image CPU latency in ms."""
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    x = np.random.rand(1, 3, imgsz, imgsz).astype(np.float32)
    for _ in range(5):              # warmup
        sess.run(None, {iname: x})
    t0 = time.perf_counter()
    for _ in range(runs):
        sess.run(None, {iname: x})
    return (time.perf_counter() - t0) / runs * 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="trained YOLO .pt weights")
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    os.makedirs(MODELS, exist_ok=True)
    fp32 = os.path.join(MODELS, "chestnut_yolo_fp32.onnx")
    int8 = os.path.join(MODELS, "chestnut_yolo_int8.onnx")

    print("1) Exporting .pt -> ONNX (FP32) ...")
    exported = YOLO(args.weights).export(
        format="onnx", imgsz=args.imgsz, opset=13, dynamic=False, simplify=False
    )
    shutil.copy(exported, fp32)

    print("2) Dynamic INT8 quantization (weights -> int8) ...")
    quantize_dynamic(fp32, int8, weight_type=QuantType.QInt8)

    print("3) Benchmarking size + CPU latency ...")
    s32, s8 = size_mb(fp32), size_mb(int8)
    l32, l8 = bench_latency(fp32, imgsz=args.imgsz), bench_latency(int8, imgsz=args.imgsz)

    print("\n==================== RESULTS ====================")
    print(f"{'':14}{'FP32':>12}{'INT8':>12}{'gain':>10}")
    print(f"{'size (MB)':14}{s32:>12.2f}{s8:>12.2f}{s32/s8:>9.2f}x")
    print(f"{'latency (ms)':14}{l32:>12.1f}{l8:>12.1f}{l32/l8:>9.2f}x")
    print("================================================")
    # machine-readable line for the README to quote
    print(f"\nSUMMARY size {s32:.2f}->{s8:.2f}MB ({s32/s8:.2f}x)  "
          f"latency {l32:.1f}->{l8:.1f}ms ({l32/l8:.2f}x)")


if __name__ == "__main__":
    main()
