"""Installed CUDA plan, graph, ownership and precision checks on synthetic data."""
from importlib.metadata import version
import json
from pathlib import Path
import sys

import numpy as np
import torch

import continuum_nvfp4 as api
from continuum_nvfp4.host import require


def main():
    require(Path(api.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()), 'install the wheel')
    require(torch.cuda.is_available(), 'CUDA required for this optional test')
    device = torch.device('cuda', torch.cuda.current_device())
    gen = np.random.default_rng(2403)
    m, n, k = 35, 39, 65
    a = gen.integers(-16, 17, (k, m), dtype=np.int64)
    w = gen.choice([-12, -8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 8, 12], (n, k))
    w.flat[::16] = 12
    # Every flat 16-value block has a peak of 2688, including the odd tail.
    # Independent integer oracle. No torch matmul appears in the reference.
    answer = ((-a.T @ w.T) * 28).astype('<f4')
    weight = torch.tensor(w * 224, device=device, dtype=torch.float32)
    plan = api.PreparedWeight.from_tensor(weight)
    require(plan.backend == 'triton', 'Triton path required')
    weight.zero_()
    p, s, g = plan.snapshot()
    require(p[-1].item() < 16 and g.item() == 1.0, 'odd nibble or scale')
    copy = api.PreparedWeight(p, s, g, (n, k))
    p.zero_()
    s.zero_()
    g.zero_()
    count = 0

    def compare(y, ref):
        nonlocal count
        require(y.dtype == torch.float32 and y.device == device, 'output contract')
        require(np.array_equal(y.cpu().numpy(), ref), 'wrong CUDA product')
        count += int(y.numel())

    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        values = torch.tensor(a/8, dtype=dtype, device=device)
        x = torch._neg_view(values.T)
        require(x.is_neg() and not x.is_contiguous(), 'view setup')
        with torch.autocast('cuda', dtype=torch.float16):
            compare(plan(x), answer)
            require(torch.is_autocast_enabled('cuda'), 'caller autocast lost')
        compare(copy(x), answer)
        require(torch.equal(values, torch.tensor(a/8, dtype=dtype, device=device)), 'caller mutated')
        require(tuple(plan(x[:0]).shape) == (0,n), 'empty input')
    # Warm up and replay a static buffer on a fresh side stream.
    static = torch.tensor((-a.T/8).copy(), device=device, dtype=torch.float32)
    plan.prepare_for_capture()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            plan(static)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        y = plan(static)
    for sign in (1, -1, 0):
        static.copy_(torch.tensor((-sign*a.T/8).copy(), device=device, dtype=torch.float32))
        graph.replay()
        compare(y, sign*answer)
    # Independent comparison against a scalar encoder for off-grid FP32 weights.
    sys.path.append(str(Path(__file__).resolve().parent))
    import oracle
    import struct
    original = gen.standard_normal((n,k), dtype=np.float32)
    activations = gen.standard_normal((m,k), dtype=np.float32)
    encoded = oracle.encode(original.ravel())
    p, s, g = encoded
    decoded = oracle.decoded(np.frombuffer(p,'u1'),np.frombuffer(s,'u1'),
                             struct.unpack('<f',g)[0], original.shape).astype('f8')
    different = api.PreparedWeight.from_tensor(torch.tensor(original,device=device))
    require(different.backend == 'triton', 'off-grid fallback')
    require(tuple(t.cpu().numpy().tobytes() for t in different.snapshot()) == encoded,
            'encoder disagrees with scalar oracle')
    expected = activations.astype('f8') @ decoded.T
    actual = different(torch.tensor(activations,device=device)).cpu().numpy().astype('f8')
    eps = 2.**-24
    tol = 2*k*eps/(1-k*eps)*(abs(activations.astype('f8')) @ abs(decoded.T)) + 1.e-12
    ratio = float(np.max(abs(actual-expected)/tol))
    require(ratio <= 1.0, 'FP64 reference bound exceeded')
    print(json.dumps(dict(version=version('continuum-nvfp4'), installed=True, backend=plan.backend,
                          mode='optimized' if sys.flags.optimize else 'normal',
                          gpu=torch.cuda.get_device_name(device), torch=str(torch.__version__),
                          counts=dict(exact=count, bounded=m*n, empty=3, graph_replays=3),
                          max_bound_ratio=ratio, packed_oracle_equal=True), allow_nan=False))


if __name__ == '__main__':
    main()
