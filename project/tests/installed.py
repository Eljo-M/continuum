"""Exercise a fresh worker while this disposable caller has incompatible CPU settings."""
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import json
import os
import struct
import sys
import numpy as np
import torch

from continuum_nvfp4 import host, Product
from continuum_nvfp4.host import require
sys.path.append(str(Path(__file__).resolve().parent))
import oracle

ROOT = Path(__file__).resolve().parent


def refused(call):
    try:
        call()
    except ValueError:
        return
    raise RuntimeError('invalid operation accepted')


def encoded(values, tag):
    a = np.asarray(values, dtype='<f4')
    if tag == 'fp32':
        return a.tobytes()
    if tag == 'fp16':
        h = a.astype('<f2')
        require(np.array_equal(h.astype('<f4'),a),'inexact FP16 fixture')
        return h.tobytes()
    bits = a.view('<u4')
    require(tag == 'bf16' and np.all((bits & 65535)==0),'inexact BF16 fixture')
    return (bits >> 16).astype('<u2').tobytes()


def cases():
    out = []
    for ad in ['fp32','bf16']:
        for wd in ['fp32','bf16']:
            for label,a,w,expected in [('tiny_input',2.**-130,2.**30,2.**-96),
                                         ('tiny_result',2.**-110,2.**-24,2.**-130),
                                         ('tiny_weight',2.**30,2.**-130,524160*2.**-115)]:
                # At the tiny weight peak the rounded global scale is 195 * 2^-149.
                # Its decoded weight is 6 * 448 * 195 * 2^-149.
                j = Product(3,4,16,encoded([a]*16+[-a]*16+[a]*16,ad),
                            encoded([w]*64,wd),ad,wd)
                ref = encoded([expected]*4+[-expected]*4+[expected]*4,'fp32')
                out.append((label,j,ref))
    # Four exactly representable matrix products. Each 16-value block
    # contains a peak, so the scale is 448 and the global multiplier is 1.
    gen = np.random.default_rng(2217)
    for ad,wd in [('fp32','fp32'),('fp16','bf16'),('bf16','fp16'),('fp32','bf16')]:
        m,n,k = 96,128,128
        a = gen.integers(-16,17,size=(m,k),dtype=np.int64)
        w = gen.choice([0,1,-1,2,-2,3,-3,4,-4,6,-6,8,-8,12,-12],(n,k)).astype(np.int64)
        w[:,::16] = 12
        j = Product(m,n,k,encoded(a/8,ad),encoded(w*224,wd),ad,wd)
        ref = encoded((a@w.T)*28,'fp32')
        out.append(('integer_oracle',j,ref))
    # Arbitrary off-grid FP32 weights, varying block scales and a partial tail.
    for m,n,k in [(37,43,67),(7,19,97),(13,31,17)]:
        x = gen.standard_normal((m,k),dtype=np.float32)
        w = gen.standard_normal((n,k),dtype=np.float32)
        p,s,g = oracle.encode(w.ravel())
        b = oracle.decoded(np.frombuffer(p,'u1'),np.frombuffer(s,'u1'),
                           struct.unpack('<f',g)[0],w.shape).astype('f8')
        truth = x.astype('f8') @ b.T
        eps = 2.**-24
        tol = (2*k*eps/(1-k*eps))*(abs(x.astype('f8'))@abs(b.T))+1.e-12
        out.append(('fp64_reference',Product(m,n,k,x.tobytes(),w.tobytes()),(truth,tol)))
    return out


def caller_state():
    return (torch.get_num_threads(),torch.get_num_interop_threads(),
            torch.backends.mkldnn.matmul.fp32_precision, torch.is_autocast_enabled('cpu'),
            torch.get_default_dtype(),struct.unpack('<f',b'\x01\0\0\0')[0]==0.,
            tuple(os.environ.get(key) for key in host.ENV))


def main():
    require(Path(host.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()),
            'install this wheel into the active interpreter before testing')
    require(torch.set_flush_denormal(False),'denormal test unavailable')
    fixtures = cases()
    # Negative expanded BF16 subnormals and a noncontiguous FP32 tensor.
    tiny = torch.full((1,16), 2.**-130, dtype=torch.bfloat16)
    x = torch._neg_view(tiny.expand(3,16))
    w = torch.full((16,4), 2.**30).T
    x2 = torch.full((16,3), 2.**-110).T
    w2 = torch._neg_view(torch.full((4,1), 2.**-24, dtype=torch.float16).expand(4,16))
    ref1 = encoded([-2.**-96]*12, 'fp32')
    ref2 = encoded([-2.**-130]*12, 'fp32')
    # Only this self-contained test caller changes its own settings.
    torch.set_num_threads(2)
    torch.backends.mkldnn.matmul.fp32_precision='bf16'
    require(torch.set_flush_denormal(True),'denormal test unavailable')
    try:
        with torch.autocast('cpu',dtype=torch.bfloat16):
            old = caller_state()
            require(old[0] == 2 and old[2]=='bf16' and old[3] and old[5], 'invalid parent control')
            require(tiny.float().tolist()[0][0] == 0.0, 'scalar control did not reproduce loss')
            first = Product.from_tensors(x, w)
            second = Product.from_tensors(x2, w2)
            require(first.x == struct.pack('<H', 0x8008)*48, 'lazy sign or BF16 subnormal lost')
            require(torch.all(tiny.view(torch.int16)==8).item(), 'expanded source modified')
            w.zero_()
            fixtures.extend([('tensor_input', first, ref1), ('tensor_result', second, ref2)])
            jobs = tuple(x[1] for x in fixtures)
            refused(lambda: Product.from_tensors(x, w2[:, :4]))
            refused(lambda: Product.from_tensors(x, w.long()))
            refused(lambda: Product.from_tensors(x, w.requires_grad_()))
            refused(lambda: Product.from_tensors(x, torch.ones(1,16).expand(10**7,16)))
            refused(lambda: Product.from_tensors(x, torch.ones(2,16, device='meta')))
            batch = host.isolated_cpu(jobs)
            tensors = batch.to_tensors(jobs)
            require(tensors[-1].view(torch.int32).numpy().tobytes()==ref2,
                    'subnormal output lost during tensor materialization')
            refused(lambda: batch.to_tensors(jobs[::-1]))
            tensors[-1].zero_()
            require(batch.outputs[-1]==ref2, 'tensor aliases immutable response')
            require(caller_state()==old,'caller settings were modified')
    finally:
        torch.set_flush_denormal(False)
        torch.backends.mkldnn.matmul.fp32_precision='none'
    # A valid product before a bad product must never escape as a partial batch.
    import subprocess
    bad = Product(1, 1, 1, struct.pack('<f', float('nan')), struct.pack('<f', 1.0))
    child = subprocess.run([sys.executable, '-I', '-B', *(['-O'] if sys.flags.optimize else []),
                            '-m', 'continuum_nvfp4._worker', '--one-thread'],
                           input=host.encode((first,bad)), env={**os.environ, **host.ENV},
                           capture_output=True, timeout=180)
    require(child.returncode == 2 and child.stdout == b'' and
            b'finite CPU input required' in child.stderr, 'partial or unexplained worker failure')
    refused(lambda: host.decode(host.encode(jobs)[:-1]))
    refused(lambda: host.decode(host.encode(jobs)+b'!'))
    refused(lambda: host.encode((first,)*33))
    rows = []
    require(len(batch.outputs)==len(fixtures),'wrong output count')
    for (label,j,ref),blob in zip(fixtures,batch.outputs):
        row = dict(kind=label,m=j.m,n=j.n,k=j.k,activation=j.activation,weight=j.weight,
                   elements=j.m*j.n,sha256=sha256(blob).hexdigest())
        if label == 'fp64_reference':
            truth,tolerance = ref
            observed=np.frombuffer(blob,'<f4').reshape(j.m,j.n).astype('f8')
            fraction = abs(observed-truth)/tolerance
            require(np.all(fraction<=1),'FP64 comparison')
            row['max_bound_ratio'] = float(np.max(fraction))
        else:
            require(blob==ref, f'wrong FP32 bits for {label}')
        rows.append(row)
    total = dict(exact=sum(r['elements'] for r in rows if r['kind']!='fp64_reference'),
                 bounded=sum(r['elements'] for r in rows if r['kind']=='fp64_reference'),
                 tiny=sum(r['elements'] for r in rows if r['kind'].startswith('tiny_')))
    data = dict(report=batch.report,rows=rows,counts=total,caller_settings_unchanged=True,
                tensor_rejections=6, scalar_roundtrip_lost_subnormal=True,
                tensor_snapshots=2, tensor_output_independent=True, wire_rejections=3,
                mixed_invalid_batch=dict(exit=child.returncode, returned_bytes=len(child.stdout)),
                caller_flushing=True, caller_threads=2, caller_autocast='bf16')
    data.update(mode='optimized' if sys.flags.optimize else 'normal',
                version=version('continuum-nvfp4'), installed=True)
    print(json.dumps(data,sort_keys=True,allow_nan=False))


if __name__ == '__main__':
    main()
