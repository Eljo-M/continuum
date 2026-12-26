# CONTINUUM

CONTINUUM packs finite weights into four-bit values with one eight-bit scale per 16 values. A reusable plan multiplies a dense activation matrix by those approximate weights. A separate CPU runner checks its arithmetic environment in a disposable process, even when the caller flushes tiny numbers to zero.

## One isolated product

```python
import torch
from continuum_nvfp4 import Product, isolated_cpu

x = torch.ones(3, 16)
w = torch.ones(4, 16)
jobs = (Product.from_tensors(x, w),)
batch = isolated_cpu(jobs)
y, = batch.to_tensors(jobs)
print(y.shape, y[0, 0].item(), batch.report["routes"])
```

This example returns a 3 by 4 matrix of 16s. The input pairs are rank-two CPU tensors with the same inner dimension, in FP32, BF16 or FP16. Detach them before use. Strided, expanded and lazy-negative views are snapshotted as integer bits. A scalar round trip such as `tensor.float().tolist()` can lose a BF16 subnormal when the parent thread flushes denormals. The adapter preserves existing bits and leaves the parent's flags alone. Arithmetic performed afterwards in that parent can still flush the result.

## Reuse a weight

```python
from continuum_nvfp4 import PreparedWeight

plan = PreparedWeight.from_tensor(w.cuda())
print(plan.backend)
y = plan(x.cuda())
```

The CUDA kernel decodes E2M1 values and E4M3FN scales to FP32 before the dot product. No native FP4 matrix instruction or model-quality improvement is claimed. The default precision is IEEE. CPU and CUDA dense fallbacks reject reduced FP32 policies and suppress local autocast.

## Review this candidate

Use Windows x64, CPython 3.12, NumPy 2.3.5 and PyTorch 2.11.0+cu128 with MKL and OpenMP. The GPU replay also requires triton-windows 3.6.0.post26 and a compatible CUDA device. All dependencies must already be available locally.

```text
python -I -B -S check_release.py
python -I -B replay.py
python -I -B replay.py --cuda
```

The first command checks files and recorded results without importing the runtime. Replay installs a wheel into a disposable environment and tests the installed API. See OPERATIONS.md for the supported limits, deployment, rollback and attribution before use.
