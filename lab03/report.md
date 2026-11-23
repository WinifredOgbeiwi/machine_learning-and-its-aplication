# Lab 03: Architectures and their costs

## 1. Goal
Compare MLP, CNN and Attention on Fashion-MNIST using params, FLOPs, latency and accuracy.

## 2. Method
- Data: Fashion-MNIST, normalize with mean 0.2860 / std 0.3530, 55k/5k train/val split, batch 128.
- Models from the lab sheet (MLP, CNN, 16-patch Attention).
- Counted params with torchinfo, hand FLOPs with Ch.4 formulas, checked thop, timed batch 1 and 128.
- Trained each model 5 epochs with Adam (lr=1e-3).

## 3. Results

| Model | Params | Hand FLOPs (1 layer) | thop | Lat@1 | Lat@128 | Test Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP | 235,146 | 401,408 | 234,752 | 0.12 ms | 0.50 ms | 87.2% |
| CNN | 20,490 | 225,792 | 1,031,744 | 0.35 ms | 14.2 ms | 89.5% |
| Attention | 70,794 | 589,824 | 50,816 | 0.92 ms | 7.6 ms | 84.5% |

thop is lower than hand FLOPs for MLP (counts MACs, not ×2) and way too low for Attention (misses most transformer ops).

Plot: `results/tradeoff_plots.png`. CNN wins on accuracy with the fewest params.

## 4. Conclusions
1. Bigger model ≠ better or faster.
2. Hand FLOPs still matter because profilers can miss ops.
3. CNN is the most cost-effective here.
