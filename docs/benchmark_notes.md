# Benchmark Notes

This document records what the current benchmark proves, what it does not prove, and what
needs to be measured before claiming real edge acceleration.

## 1. Current Benchmark

| Hardware / runtime | Format | Model size | Latency | Status |
|---|---|---:|---:|---|
| Mac CPU / ONNX Runtime | ONNX FP32 | 11.58 MB | 46.4 ms | measured |
| Mac CPU / ONNX Runtime | ONNX INT8 dynamic | 3.33 MB | 127.3 ms | measured |

The measured result is a size win, not a latency win:

- Size improves from 11.58 MB to 3.33 MB, about 3.48x smaller.
- CPU latency regresses from 46.4 ms to 127.3 ms on this benchmark.
- The regression is expected for dynamic weight quantization on a convolution-heavy
  detector when the CPU path does not provide native INT8 convolution acceleration.

## 2. Reproduction Command

```bash
pip install -r requirements.txt
python quantize_benchmark.py --weights /path/to/best.pt --imgsz 640
```

The script prints a `SUMMARY` line:

```text
SUMMARY size 11.58->3.33MB (3.48x) latency 46.4->127.3ms (0.36x)
```

Use the actual printed output when updating the README or resume. Do not manually invent
numbers.

## 3. What This Proves

1. The model can be exported from PyTorch / Ultralytics to ONNX FP32.
2. ONNXRuntime dynamic quantization can produce an INT8-weight ONNX artifact.
3. The quantized artifact is substantially smaller.
4. Dynamic INT8 quantization does not guarantee faster inference for YOLO-style convolution
   detectors on a general CPU.
5. A deployability decision should consider target hardware, runtime backend, calibration,
   latency, memory, and accuracy together.

## 4. What This Does Not Prove

Do not claim:

- INT8 made the model faster.
- The model is production-ready on an edge device.
- TensorRT, CoreML, RKNN, NPU, or Jetson acceleration has been measured.
- Accuracy after quantization has been fully validated.

## 5. Next Benchmark Targets

| Priority | Target | Why it matters | Status |
|---|---|---|---|
| P0 | ONNX FP32 vs INT8 on the same CPU | Baseline size/latency comparison | done |
| P1 | Accuracy check before/after quantization | Quantization can damage outputs | TODO |
| P1 | Static / QDQ quantization with calibration | More suitable for conv detectors | TODO |
| P2 | CoreML export on Apple Silicon | Local hardware path for Apple devices | TODO |
| P2 | TensorRT FP16 / INT8 on Jetson | Common robot/edge AI deployment path | TODO |
| P2 | RKNN INT8 on RK3588 | Low-cost embedded NPU path | TODO |

## 6. Resume-Safe Wording

Current safe wording:

> Exported a trained YOLO detector to ONNX and benchmarked dynamic INT8 quantization:
> model size reduced from 11.58 MB to 3.33 MB, while CPU latency regressed from 46.4 ms
> to 127.3 ms, showing that real edge speedup requires static/QDQ calibration and
> hardware INT8 acceleration.

Do not use yet:

> INT8 acceleration improved inference speed.

That statement is false for the current benchmark.

