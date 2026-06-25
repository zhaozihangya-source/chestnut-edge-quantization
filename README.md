# Chestnut Edge Quantization — INT8 量化与边缘部署基准

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-Runtime-005CED?logo=onnx&logoColor=white)
![YOLO11](https://img.shields.io/badge/YOLO11-Ultralytics-00B8D9)
![INT8](https://img.shields.io/badge/Quantization-INT8-EE4C2C)
![License](https://img.shields.io/badge/License-MIT-3DA639)

> **TL;DR** — 自训 YOLO 检测模型 INT8 量化，体积 **↓3.5×**（11.6→3.3MB）；并诚实基准 + 分析卷积量化在 CPU/边缘上的真实权衡。

> Quantize a self-trained **YOLO11-seg chestnut detector** to **INT8** for edge
> deployment, then benchmark size & CPU latency FP32 vs INT8 — and honestly
> analyze where dynamic quantization helps and where it doesn't.

把自训练的**板栗检测 YOLO 模型**做 **INT8 量化**用于边缘部署，并基准测试 FP32 vs INT8 的
体积与延迟。重点是**如实测量 + 分析量化的真实权衡**（而非套用"量化=更快"的口号）。

## Pipeline / 流程

```text
best.pt (PyTorch, 5.7MB)
  → ONNX FP32 (ultralytics export)
  → ONNX INT8 (onnxruntime dynamic quantization, weights → int8)
  → benchmark: model size + CPU latency
```

## Results / 实测结果

Model: YOLO11n-seg (2.83M params), input 640×640, ONNX Runtime CPU.

| | FP32 | INT8 | gain |
|---|---:|---:|---:|
| **Model size** | 11.58 MB | **3.33 MB** | **3.48× smaller** |
| CPU latency | 46.4 ms | 127.3 ms | 0.36× (slower) |

## Benchmark matrix / 基准矩阵

| Hardware / runtime | Format | Model size | Latency | Status |
|---|---|---:|---:|---|
| Mac CPU / ONNX Runtime | ONNX FP32 | 11.58 MB | 46.4 ms | measured |
| Mac CPU / ONNX Runtime | ONNX INT8 dynamic | 3.33 MB | 127.3 ms | measured |
| Apple Silicon / CoreML | CoreML FP16 / INT8 | TBD | TBD | planned |
| Jetson / TensorRT | TensorRT FP16 / INT8 | TBD | TBD | planned |
| RK3588 / NPU | RKNN / INT8 | TBD | TBD | planned |

Detailed benchmark protocol, caveats, and edge-deployment roadmap are tracked in
[`docs/benchmark_notes.md`](docs/benchmark_notes.md).

## Analysis / 关键分析（这才是重点）

- ✅ **Size / memory win is real:** INT8 weight quantization shrinks the model **3.5×**
  (11.6 → 3.3 MB). For edge devices this means less flash, less memory bandwidth, faster
  load — the main reason to quantize for deployment. 体积压缩 3.5×，是边缘部署的核心收益。
- ⚠️ **Latency regressed on this CPU — and that's expected:** *dynamic* quantization is
  designed for **Transformer / Linear-heavy** models. On a **conv-heavy** detector running
  on a general CPU **without native INT8 conv acceleration**, the inserted quantize/dequantize
  ops cost more than they save. 动态量化适合线性层为主的模型；卷积网络在无 INT8 加速的 CPU 上反而变慢。
- 🎯 **What real edge speedup needs:** **static / QDQ quantization with calibration** + INT8
  hardware (edge **NPU / DSP**, or TensorRT/CoreML INT8). 真正的边缘提速要靠静态量化(带校准) + 端侧 INT8 硬件。

> Takeaway: I can quantize, benchmark, and **read the numbers critically** instead of
> reporting a fake speedup. 能量化、能基准、更能正确解读结果。

## Tech stack

`Python` · `Ultralytics YOLO11` · `ONNX` · `ONNX Runtime` (dynamic quantization)

## Usage

```bash
pip install -r requirements.txt
python quantize_benchmark.py --weights /path/to/best.pt
```

## Notes

- The chestnut detector (`best.pt`) is **my own model**, trained in
  [chestnut-cv-pipeline](https://github.com/zhaozihangya-source/chestnut-cv-pipeline).
- ONNX artifacts are build outputs and are git-ignored; run the script to reproduce.

## Author

**Zhao Zihang / 赵梓航** — agricultural CV · model optimization · automation.
