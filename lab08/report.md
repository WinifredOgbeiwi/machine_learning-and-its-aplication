# Lab 08: Quantization and export

## 1. Goal
Hand-quantize weights, apply dynamic/static PTQ (backend `fbgemm` on AMD64/Windows), export to ONNX, and pick deploy variants from accuracy / latency / size.

## 2. Method
- Model: Lab 7 `BigCNN` (~1.03M) on Fashion-MNIST; also global-90% pruned and KD student `SmallCNN`.
- Manual quant: symmetric, zero-point 0, scale = max(|W|)/(2^{b−1}−1); per-tensor vs per-channel on first conv.
- Dynamic PTQ: `quantize_dynamic` on `nn.Linear`, `dtype=qint8`.
- Static PTQ: fuse Conv/Linear+ReLU, calibrate on **500** random train images, convert.
- ONNX: `torch.onnx.export` → ONNX Runtime CPU; require max |Δ| < 1e−4.
- Plot: `results/variant_tradeoffs.png`.

## 3. Results

### Task 1 — manual quantization MSE (first conv `64×1×3×3`)
| Bits | Per-tensor MSE | Per-channel MSE |
| ---: | ---: | ---: |
| 8 | 1.06e−6 | **5.39e−7** |
| 4 | 3.46e−4 | **1.68e−4** |
| 2 | 2.05e−2 | **9.30e−3** |

Error grows as bits drop. Per-channel always roughly halves MSE vs per-tensor because each output channel gets its own scale.

### Tasks 2–5 — variant table
Backend recorded: **fbgemm**.

| Variant | Acc | Size (KB) | Latency (ms) |
| --- | ---: | ---: | ---: |
| baseline | 0.880 | 4021 | 1.62 |
| pruned (global 90%) | **0.905** | 4021 | 1.72 |
| distilled (KD student) | 0.857 | 401 | 1.12 |
| dynamic_quant | 0.880 | 3822 | 2.63 |
| static_quant | 0.879 | **1034** | 0.99 |
| pruned + dynamic_quant | **0.905** | 3822 | 2.03 |
| distilled + dynamic_quant | 0.855 | 376 | 0.97 |
| distilled + static_quant | 0.852 | **115** | **0.69** |
| ONNX Runtime | 0.880 | 4019 | **0.42** |

Dynamic quant only hits Linear layers, so size barely drops and CPU latency can worsen (extra packing). Static quantizes activations + weights → ~4× smaller baseline and faster. Distilled+static is the size/latency winner (~115 KB, 0.69 ms) with a modest accuracy trade.

**Calibration:** the 500-image subset must look like real data (class mix, scale/contrast). A biased calib set sets wrong activation ranges → clipping or unused bins → accuracy loss.

### Task 4 — ONNX
max |PyTorch − ORT| = **4.77e−7** (pass ≪ 1e−4). ORT median latency 0.42 ms.

### Deploy picks
| Target | Choice |
| --- | --- |
| Cloud | baseline / ONNX Runtime (max accuracy; size free) |
| Edge | static_quant or pruned+dynamic_quant |
| Mobile | distilled+dynamic_quant |
| TinyML | distilled+static_quant |

## 4. Project milestone (task 6)
LEDGAR Lab-4-style pipeline + TF-IDF/LR baseline under `project/`:
- test micro-F1 **0.864** (≥ 0.80 goal), latency **27 ms** (≤ 50 ms), size ~40 MB (over 5 MB — needs later compression).
- Artifacts: `project/results/{validation_report.json,baseline.joblib,metrics.json,processed_sha256.txt}`.

## 5. Conclusions
1. Lower bit-width → higher MSE; per-channel beats per-tensor.
2. Static PTQ is the real compression win on this CNN; dynamic Linear-only is a weak size lever.
3. ONNX matches FP32 numerically and was the fastest single-sample path here.
4. Combine distillation + static quant for TinyML/mobile; keep full/ONNX for cloud.
