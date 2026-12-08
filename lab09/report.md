# Lab 09: Benchmarking and acceleration concepts

## 1. Goal
Follow a written Ch. 12.4 protocol for Fashion-MNIST CNN inference: latency percentiles, throughput/thread scaling, roofline classification, CodeCarbon estimates, and an honest PyTorch vs ONNX Runtime comparison.

## 2. Protocol (Task 1)
Written **before** measuring: [`protocol.md`](protocol.md).

| Item | Setting |
| --- | --- |
| Workload | single-sample inference, Lab 8 `BigCNN` |
| Metrics | latency p50/p95/p99; throughput (samp/s) |
| Warm-up / reps / seed | 10 / 100 / 42 |
| Machine | AMD Ryzen 5 7530U (6C/12T), Windows, AC power |
| Timer | `time.perf_counter` |

## 3. Results

### Task 2 — single-sample latency
| | ms |
| --- | ---: |
| Cold start (no warm-up) | 13.4 |
| p50 | 2.67 |
| p95 | 18.6 |
| p99 | 36.2 |

Histogram: `results/latency_hist.png`. Cold start is several× the warm p50 (first-call / allocator / library init). Heavy p95/p99 tails show why a single mean is dishonest on a laptop under OS noise.

### Task 3 — throughput vs batch
| Batch | Throughput (samp/s) |
| ---: | ---: |
| 1 | 337 |
| 2 | 383 |
| 4 | 549 |
| 8 | 821 |
| 16 | 857 |
| 32 | 821 |
| 64 | 900 |
| 128 | 1431 |

Gains flatten after batch **8–16** (`throughput_plateau_batch≈16`); further jumps (e.g. 128) are inconsistent with smooth scaling and should be treated cautiously. Plot: `results/throughput_batch.png`.

### Task 4 — thread scaling
| Threads | Speedup vs 1T | Ideal |
| ---: | ---: | ---: |
| 1 | 1.00× | 1× |
| 2 | 1.72× | 2× |
| 4 | 1.98× | 4× |
| 8 | 1.53× | 8× |
| 12 | 2.07× | 12× |

Far below ideal linear speedup — small CNN + batch-1 is not enough parallel work; overhead / contention hurts beyond ~4 threads. Plot: `results/thread_speedup.png`.

### Task 5 — roofline-style
Published peaks used: **~432 GFLOP/s** FP32 (6×4.5 GHz×16), **~51.2 GB/s** DDR4-3200 dual-channel; ridge ≈ **8.4 FLOP/byte**.

| Workload | Achieved | AI (FLOP/byte) | Class |
| --- | ---: | ---: | --- |
| GEMM 128…2048 | 80–329 GFLOP/s | 21–341 | **compute-bound** (AI ≫ ridge) |
| elemwise add (large N) | ~9–10 GB/s | 0.083 | **memory-bound** |

Small adds can look “above” DRAM peak via cache; large-N bandwidth (~9 GB/s) is the honest DRAM-bound signal. Plot: `results/roofline.png`.

### Task 6 — energy / carbon (CodeCarbon)
| Run | Energy (kWh) | CO₂eq (kg) |
| --- | ---: | ---: |
| Train (1 pass, 2048 imgs) | 6.1e−5 | 1.6e−5 |
| Inference (500 forwards) | 1.2e−5 | 3.1e−6 |

**Estimates only** — CodeCarbon uses power models and grid carbon intensity, not a wattmeter; short runs make relative error large. Useful for order-of-magnitude train vs infer, not absolute billing.

### Task 7 — PyTorch vs ONNX Runtime (same protocol)
Three back-to-back p50 runs:

| Runtime | mean p50 (ms) | run-to-run σ |
| --- | ---: | ---: |
| PyTorch | 1.48 | 0.14 |
| ONNX Runtime | **0.46** | 0.003 |

|Δ| ≈ 1.03 ms **exceeds** combined run-to-run variation → ORT is faster here in a statistically honest sense (~3× on p50).

## 4. Conclusions
1. Always warm up and report percentiles; cold start and tail latency dominate UX.
2. Batching helps until the CPU/runtime saturates (~batch 8–16 here).
3. Thread scaling is sublinear for this small inference graph.
4. Dense GEMM is compute-bound; streaming element-wise add is memory-bound.
5. CodeCarbon is directional; state the limitations.
6. ORT beat PyTorch by more than measurement noise under this protocol.
