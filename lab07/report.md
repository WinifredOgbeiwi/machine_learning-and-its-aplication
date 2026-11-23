# Lab 07: Compression — pruning and distillation

## 1. Goal
Train a ~1M CNN on Fashion-MNIST, prune it (global / layer-wise / structured), distill into a ~100k student, and compare accuracy, size, latency, compute and energy.

## 2. Method
- Teacher/baseline: `BigCNN` (~1.03M params), 5 epochs Adam.
- Magnitude pruning at sparsity `[0, 0.25, 0.5, 0.75, 0.9, 0.95]` globally and per layer; fine-tune 3 epochs with fixed masks.
- Structured pruning: drop filters by L2 at 10/25/50%, then fine-tune 3 epochs.
- Distillation: student `SmallCNN` (~102k), `T=4`, `alpha=0.5`, loss = α·CE + (1−α)·T²·KL; also train the same student with CE only.
- Latency: median of 100 batch-1 runs. Size: dense `.pt` vs sparse (nonzero values + int32 indices). Energy proxy: latency × dense size.

## 3. Results

### Baseline
| Model | Acc | Params | Dense size | Latency |
| --- | ---: | ---: | ---: | ---: |
| BigCNN | 0.880 | 1,028,106 | 4020 KB | 1.96 ms |

### Pruning (test acc after fine-tune)
| Sparsity | Global | Layer-wise |
| ---: | ---: | ---: |
| 0.00 | 0.880 | 0.880 |
| 0.25 | 0.912 | 0.917 |
| 0.50 | 0.912 | 0.905 |
| 0.75 | 0.904 | 0.893 |
| 0.90 | 0.909 | 0.885 |
| 0.95 | 0.898 | 0.806 |

Structured: 10% filters → 0.908 | 25% → 0.913 | 50% → 0.905

Plot: `results/sparsity_curves.png`.

### Latency / size (honest view)
| Model | Dense KB | Sparse KB | Latency |
| --- | ---: | ---: | ---: |
| Baseline | 4020 | 8032 | 1.96 ms |
| Global 90% prune | 4020 | **810** | 1.94 ms |

Sparse format is ~5× smaller at 90% sparsity, but dense CPU latency barely changes — unstructured zeros still go through dense matmul/conv kernels unless you use a sparse runtime.

### Distillation
| Model | Acc | Params | Dense KB | Latency |
| --- | ---: | ---: | ---: | ---: |
| Student + KD | 0.848 | 101,578 | 400 | 0.78 ms |
| Student CE only | 0.860 | 101,578 | 400 | 0.81 ms |

Student is ~10× smaller and ~2.4× faster than the teacher. On this short budget, plain CE slightly beat KD.

### Ch. 9 efficiency pillars
| Pillar | Baseline | Pruned 90% | Distilled student |
| --- | --- | --- | --- |
| Data | Fashion-MNIST | same | same |
| Model | 1.03M dense | same param count, 90% zeros | 102k dense |
| Compute / latency | 1.96 ms | ~same on dense CPU | **0.78 ms** |
| Energy (proxy) | high | similar | **~25× lower** |

## 4. Conclusions
1. Moderate pruning + fine-tune kept (even improved) accuracy; extreme layer-wise 95% hurt a lot.
2. Unstructured sparsity saves storage, not dense-CPU speed.
3. A small student is the cleaner win for latency/size/energy; KD did not beat CE here in 8 epochs.
