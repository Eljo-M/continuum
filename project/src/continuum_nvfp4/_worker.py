"""Private worker for host.isolated_cpu. Never run setup in the caller."""
import os
import platform
import re
import sys

from . import host
from .host import require


def process_contract():
    require(sys.flags.isolated and sys.flags.dont_write_bytecode, 'isolated Python required')
    require(sys.platform=='win32' and platform.machine().lower() in ('amd64','x86_64') and
            sys.maxsize == (1<<63)-1 and sys.byteorder=='little' and
            sys.implementation.name=='cpython' and sys.version_info[:2]==(3,12),
            'requires Windows x64 and CPython 3.12')
    require(all(os.environ.get(k)==v for k,v in host.ENV.items()),'unexpected worker environment')


def setup():
    # Torch has no matching inter-op environment setting in this profile.
    # This change is explicit, once, only in this disposable worker.
    process_contract()
    import torch
    require(torch.__version__==host.TORCH,'unsupported PyTorch build')
    require(torch.get_num_threads()==1, 'intra-op threads must already equal one')
    torch.set_num_interop_threads(1)
    from . import _prepared as continuum_guard
    return torch,continuum_guard


def inspect_backend(text):
    require('ATen parallel backend: OpenMP' in text, 'unverified ATen backend')
    keys = ['at::get_num_threads()', 'at::get_num_interop_threads()',
            'omp_get_max_threads()', 'mkl_get_max_threads()']
    maxima = []
    for key in keys:
        hits = re.findall(r'^\s*'+re.escape(key)+r'\s*:\s*(\d+)\s*$',text,flags=re.MULTILINE)
        require(hits==['1'], 'unexpected backend maximum for '+key)
        maxima.append(int(hits[0]))
    return maxima


def precision_probe(torch,core):
    """Check DAZ and FTZ separately on actual 16 by 64 matrix products."""
    core._require_gradual_cpu()
    core._require_full_precision(torch.device('cpu'))
    a = torch.full((16,64),0x80000,dtype=torch.int32,device='cpu').view(torch.float32)
    w = torch.full((64,16),2.**30,dtype=torch.float32,device='cpu')
    # 64 * 2^-130 * 2^30 is the normal float32 number 2^-94.
    require(bool(((a @ w).view(torch.int32) == ((127-94)<<23)).all().item()),
            'subnormal inputs lost in CPU matmul')
    a.fill_(2.**-110)
    w.fill_(2.**-26)
    # Both inputs are normal and their product sum is subnormal, 2^-130.
    require(bool(((a @ w).view(torch.int32) == 0x80000).all().item()),
            'subnormal outputs lost in CPU matmul')


def verify(torch,core):
    process_contract()
    require(torch.__version__==host.TORCH and torch.backends.mkl.is_available() and
            torch.backends.openmp.is_available(), 'unsupported library configuration')
    require(torch.get_num_threads()==1 and torch.get_num_interop_threads()==1,
            'thread configuration changed')
    require(torch.get_default_dtype()==torch.float32 and torch.get_default_device().type=='cpu'
            and not torch.cuda.is_initialized() and not torch.is_autocast_enabled('cpu'),
            'nondefault dtype, device or autocast')
    maxima = inspect_backend(torch.__config__.parallel_info())
    precision_probe(torch,core)
    return maxima


def tensor(torch, raw, rows, cols, tag):
    dt = {'fp32':torch.float32,'bf16':torch.bfloat16,'fp16':torch.float16}[tag]
    result = torch.frombuffer(bytearray(raw),dtype=dt).reshape(rows,cols)
    require(result.device.type=='cpu' and bool(torch.isfinite(result).all().item()),
            'finite CPU input required')
    return result


def compute(torch,core,jobs):
    host.validate(jobs)
    outputs, routes = [],set()
    with torch.inference_mode():
        maxima = verify(torch,core)
        for j in jobs:
            x = tensor(torch,j.x,j.m,j.k,j.activation)
            w = tensor(torch,j.w,j.n,j.k,j.weight)
            plan = core.PreparedWeight.from_tensor(w)
            require(plan.backend in ('dense_fp32','dense_fp64_tiny'), 'unexpected route')
            routes.add(plan.backend)
            y = plan(x)
            require(y.dtype==torch.float32 and y.device.type=='cpu' and tuple(y.shape)==(j.m,j.n)
                    and bool(torch.isfinite(y).all().item()),'finite FP32 output required')
            outputs.append(y.contiguous().numpy().tobytes())
            maxima = verify(torch,core)
    report = dict(profile=host.PROFILE,torch=str(torch.__version__),maxima=maxima,
                  checks=len(jobs)+1,routes=sorted(routes))
    return host.serialize_report(jobs,outputs,report)


def main():
    require(sys.argv[1:]==['--one-thread'],'explicit one-thread profile required')
    process_contract()
    jobs = host.decode(sys.stdin.buffer.read(host.MAX_INPUT+1))
    torch,core = setup()
    payload = compute(torch,core,jobs)
    # Never release a partial product when another product or final check fails.
    sys.stdout.buffer.write(payload)
    sys.stdout.buffer.flush()


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'CPU profile refusal ({type(exc).__name__}) {str(exc)[:180]}', file=sys.stderr)
        raise SystemExit(2)
