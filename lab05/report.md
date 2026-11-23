# Lab 05: Frameworks and automatic differentiation

## 1. Goal
Build a scalar autograd engine, check gradients, train a small net, and compare eager/trace + tensor layout.

## 2. Method
- `Value` stores data, grad, parents and local backward.
- Ops: +, *, **, ReLU (+ exp/log for BCE).
- Backward: topo sort, output grad=1, accumulate with `+=`.
- Checked `((a*b+c)**2).relu()` vs PyTorch and numerical grads.
- Moons: 2→8→1, median of 5 runs vs PyTorch.
- Eager vs compile/trace; contiguous vs `.t()` view.

## 3. Results
- Grad check: max diff ~2.8e-9 (pass < 1e-6)
- Moons: my engine ~2.0 s, PyTorch ~0.025 s (~80× faster)
- Eager ~11 ms, trace ~6 ms
- Contiguous row-sum ~4 ms, non-contiguous ~13 ms (~3× slower)

## 4. Conclusions
1. The scalar engine matches PyTorch grads.
2. Frameworks win because of vectorization.
3. Tracing helps a bit; memory layout still matters a lot.
