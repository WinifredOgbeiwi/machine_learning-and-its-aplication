# Lab 9 Benchmark Protocol (written before measuring)

Ch. 12.4 checklist — controlled inference benchmark.

## Workload
- Model: Fashion-MNIST `BigCNN` (~1.03M params) from Lab 7/8 (`lab08/results/baseline.pt`).
- Task: **single-sample inference** (batch=1) unless a study varies batch size.
- Input: `float32` tensor shape `(1, 1, 28, 28)`, values ~ N(0,1) (fixed seed).
- Frameworks: PyTorch CPU; ONNX Runtime CPU for task 7.
- Device: laptop CPU only (no CUDA).

## Metrics
- **Latency**: wall-clock seconds per forward; report **p50 / p95 / p99** (not a single mean).
- **Throughput**: samples/sec = `batch_size / mean_latency` at each batch size.
- Secondary: energy (kWh) and CO₂eq (kg) via CodeCarbon for one short train and one inference loop.

## Timing procedure
| Setting | Value |
| --- | --- |
| Warm-up | 10 forwards (discarded) |
| Measured reps | 100 |
| Seed | 42 |
| Timer | `time.perf_counter` |
| Sync | N/A (CPU); no async GPU queues |

Cold-start study: record the **first** timed call separately (no warm-up) vs post-warm-up distribution.

## Controlled conditions (operator checklist)
- [ ] Close nonessential apps / browser tabs
- [ ] Plug in laptop (AC power, not battery)
- [ ] Fixed process affinity not required; set `torch.set_num_threads` only when studying threads
- [ ] Do not change power plan mid-run
- [ ] Record machine: CPU model, core/thread count, OS, library versions

## Studies (order)
1. Single-sample latency percentiles + histogram + cold start
2. Throughput vs batch `[1,2,4,8,16,32,64,128]`
3. Thread count `[1,2,4,8,max]` speedup vs ideal
4. Roofline microbenchmarks (GEMM sizes + element-wise add)
5. CodeCarbon: one training epoch slice + inference loop
6. PyTorch vs ONNX Runtime under **identical** warm-up/reps/seed

## Honesty rules
- Report percentiles and run-to-run spread; do not claim a winner unless |Δ| exceeds variation.
- CodeCarbon numbers are **estimates** (power models / grid intensity, not a lab wattmeter).
- Roofline peaks are published/theoretical CPU peaks, not measured hardware counters.
