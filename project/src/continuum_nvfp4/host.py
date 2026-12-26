"""Opt-in, one-shot local CPU inference. Byte API needs no caller-side torch import."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from struct import Struct
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
MAX_INPUT = 8 << 20
MAX_OUTPUT = 4 << 20
MAX_MACS = 32 << 20
MAX_BATCH = 32
MAX_META = 4096
WIRE = Struct('!4sH')
DIM = Struct('!HHHBB')
DTYPES = ('fp32', 'fp16', 'bf16')
ENV = {
    'OMP_NUM_THREADS': '1', 'OMP_THREAD_LIMIT': '1', 'OMP_DYNAMIC': 'FALSE',
    'MKL_NUM_THREADS': '1', 'MKL_DYNAMIC': 'FALSE', 'OPENBLAS_NUM_THREADS': '1',
    'NUMEXPR_NUM_THREADS': '1', 'BLIS_NUM_THREADS': '1', 'CUDA_VISIBLE_DEVICES': ''
}
PROFILE = 'windows-x64-cpython312-torch211-cu128-mkl-cpu1'
TORCH = '2.11.0+cu128'


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def layout(m, n, k, activation, weight):
    require(all(type(v) is int for v in (m,n,k)) and 1 <= m <= 256 and 1 <= n <= 256 and
            1 <= k <= 1024, 'unsupported dimensions')
    require(all(type(v) is str and v in DTYPES for v in (activation,weight)), 'unsupported dtype')
    return m*k*(4 if activation == 'fp32' else 2), n*k*(4 if weight == 'fp32' else 2)


@dataclass(frozen=True)
class Product:
    """Contiguous little-endian activations [m,k] and unquantized weights [n,k]."""
    m: int
    n: int
    k: int
    x: bytes
    w: bytes
    activation: str = 'fp32'
    weight: str = 'fp32'

    def __post_init__(self):
        a,b = layout(self.m,self.n,self.k,self.activation,self.weight)
        require(type(self.x) is bytes and type(self.w) is bytes and len(self.x)==a and len(self.w)==b,
                'immutable data of exact byte length required')

    @classmethod
    def from_tensors(cls, x, w):
        """Snapshot two dense, rank-two CPU inputs without any floating-point math.

        Input writes must finish before this call. This snapshots the stored bits,
        including a lazy sign if present. It cannot recover earlier rounding.
        """
        import torch
        tags = {torch.float32: 'fp32', torch.float16: 'fp16', torch.bfloat16: 'bf16'}
        require(sys.byteorder == 'little', 'little-endian caller required')
        for t in (x, w):
            require(type(t) is torch.Tensor and not t.is_nested and
                    t.layout == torch.strided and t.device.type == 'cpu' and
                    t.dtype in tags and t.ndim == 2 and not t.requires_grad and
                    not t.is_conj() and not t.has_names(), 'plain CPU inference matrix required')
        m, k = x.shape
        n, other = w.shape
        require(other == k, 'inner dimension mismatch')
        a, b = tags[x.dtype], tags[w.dtype]
        layout(m, n, k, a, b)  # Bound expanded views before materializing them.

        def snapshot(t):
            negative = t.is_neg()
            bits = torch._neg_view(t) if negative else t
            require(not bits.is_neg(), 'unexpected sign metadata')
            width = t.element_size()
            words = bits.view(torch.int32 if width == 4 else torch.int16)
            raw = words.contiguous().numpy().tobytes()
            if negative:
                # The caller can have FTZ/DAZ enabled. Flip the logical sign
                # on a copy, even if many logical elements share storage.
                signed = bytearray(raw)
                signed[width-1::width] = raw[width-1::width].translate(_SIGN)
                return bytes(signed)
            return raw

        return cls(m, n, k, snapshot(x), snapshot(w), a, b)


_SIGN = bytes(i ^ 0x80 for i in range(256))


def validate(jobs):
    require(type(jobs) is tuple and 1 <= len(jobs) <= MAX_BATCH and
            all(type(j) is Product for j in jobs), 'bounded immutable batch required')
    require(sum(len(j.x)+len(j.w)+DIM.size for j in jobs)+WIRE.size <= MAX_INPUT and
            sum(j.m*j.n*4 for j in jobs) <= MAX_OUTPUT and sum(j.m*j.n*j.k for j in jobs) <= MAX_MACS,
            'batch budget exceeded')


def encode(jobs):
    validate(jobs)
    parts = [WIRE.pack(b'CH22',len(jobs))]
    for j in jobs:
        parts.extend([DIM.pack(j.m,j.n,j.k,DTYPES.index(j.activation),DTYPES.index(j.weight)),j.x,j.w])
    return b''.join(parts)


def decode(body):
    require(type(body) is bytes and WIRE.size <= len(body) <= MAX_INPUT, 'input extent')
    magic,count = WIRE.unpack_from(body)
    require(magic==b'CH22' and 1<=count<=MAX_BATCH,'input version or count')
    offset = WIRE.size
    jobs = []
    for _ in range(count):
        require(offset+DIM.size<=len(body),'missing dimensions')
        m,n,k,a,b = DIM.unpack_from(body,offset)
        offset += DIM.size
        require(a<len(DTYPES) and b<len(DTYPES),'invalid dtype code')
        x,w = layout(m,n,k,DTYPES[a],DTYPES[b])
        end = offset+x+w
        require(end<=len(body),'truncated tensor')
        jobs.append(Product(m,n,k,body[offset:offset+x],body[offset+x:end],DTYPES[a],DTYPES[b]))
        offset = end
    require(offset==len(body),'trailing request bytes')
    jobs = tuple(jobs)
    validate(jobs)
    return jobs


@dataclass(frozen=True)
class BatchResult:
    """One contiguous little-endian FP32 [m,n] output per input product."""
    outputs: tuple[bytes, ...]
    report: dict

    def to_tensors(self, jobs):
        """Return independent FP32 matrices, checking original input and output bindings."""
        import torch
        require(sys.byteorder == 'little' and self.report.get('request') == sha256(encode(jobs)).hexdigest(),
                'wrong job batch or byte order')
        require(len(self.outputs) == len(jobs) and
                all(type(buf) is bytes and len(buf) == j.m*j.n*4 for buf, j in zip(self.outputs, jobs)) and
                self.report.get('result') == sha256(b''.join(self.outputs)).hexdigest(),
                'wrong response bytes')
        return tuple(torch.frombuffer(bytearray(buf), dtype=torch.float32).reshape(j.m, j.n)
                     for buf, j in zip(self.outputs, jobs))


def serialize_report(jobs, outputs, report):
    blob = b''.join(outputs)
    meta = dict(report, request=sha256(encode(jobs)).hexdigest(), result=sha256(blob).hexdigest())
    raw = json.dumps(meta,sort_keys=True,separators=(',',':'),allow_nan=False).encode('ascii')
    require(len(raw)<=MAX_META, 'report too large')
    return WIRE.pack(b'CR22',len(raw))+raw+blob


def parse_response(jobs, data):
    validate(jobs)
    require(type(data) is bytes and WIRE.size<len(data)<=MAX_META+WIRE.size+MAX_OUTPUT,
            'invalid response extent')
    magic,size = WIRE.unpack_from(data)
    stop = WIRE.size+size
    require(magic==b'CR22' and 1<=size<=MAX_META and
            len(data)-stop==sum(j.m*j.n*4 for j in jobs),'invalid response length')
    report = json.loads(data[WIRE.size:stop].decode('ascii'))
    require(type(report) is dict and set(report)=={'request','result','torch','profile','maxima',
                                                  'checks','routes'} and
            json.dumps(report,sort_keys=True,separators=(',',':'),allow_nan=False).encode('ascii')
            ==data[WIRE.size:stop] and type(report['checks']) is int and
            type(report['maxima']) is list and all(type(v) is int for v in report['maxima']) and
            report.get('request')==sha256(encode(jobs)).hexdigest() and
            report.get('result')==sha256(data[stop:]).hexdigest() and report.get('profile')==PROFILE
            and report.get('torch')==TORCH and report.get('checks')==len(jobs)+1 and
            report.get('routes') in (['dense_fp32'],['dense_fp64_tiny'],['dense_fp32','dense_fp64_tiny'])
            and report.get('maxima')==[1,1,1,1], 'unverified worker report')
    pieces = []
    for j in jobs:
        end = stop + 4*j.m*j.n
        pieces.append(data[stop:end])
        stop = end
    return BatchResult(tuple(pieces),report)


def isolated_cpu(jobs):
    """Run in one fresh, explicitly single-thread CPU child process.

    Only the child's environment and PyTorch inter-op pool are configured.
    Never changes the caller's thread counts, precision settings or environment.
    The entire batch fails if any product is invalid or any check fails.
    """
    payload = encode(jobs)
    args = [sys.executable, '-I', '-B', *(['-O'] if sys.flags.optimize else []),
            '-m', 'continuum_nvfp4._worker', '--one-thread']
    env = {**os.environ, **ENV}
    result = subprocess.run(args, input=payload, capture_output=True, env=env, cwd=ROOT, timeout=180)
    if result.returncode:
        raise RuntimeError('Isolated CPU batch refused. '+result.stderr[:260].decode(errors='replace'))
    return parse_response(jobs,result.stdout)
