"""One end-to-end case using three installed wheels on one non-default CUDA stream."""
from hashlib import sha256
from pathlib import Path
import json
import sys


def need(ok, message):
    if not ok:
        raise ValueError(message)


def reject(fn):
    try:
        fn()
    except (ValueError, TypeError):
        return
    raise RuntimeError("invalid input accepted")


def run(folder):
    sys.path.insert(0,str(folder))
    import numpy as np
    import torch
    import continuum_nvfp4 as inference
    import kestrel_batch as writer
    import latticeir_fixed as compiler
    from latticeir_fixed.fusion import FmaThenBias
    for module in (inference, writer, compiler):
        need(Path(module.__file__).resolve().is_relative_to(folder), "wrong module")
    # The reference uses only signed integers. All inputs and intermediate
    # results are exactly representable in the specified binary formats.
    m, k, n = 1024, 512, 33
    rows = np.arange(m, dtype=np.int32)[:,None]
    cols = np.arange(k, dtype=np.int32)
    picked = np.arange(1,k,4,dtype=np.int64)
    base = (rows*13+cols*7)%65-32
    updates = [((rows*3+cols[picked]*11+5*t)%69-34).astype(np.int32) for t in range(16)]
    expected = base.copy()
    expected[:,picked] = updates[-1]
    bias = (cols%19)-9
    twice = 3*expected + 2*bias
    offset = (5*cols)%11 - 5
    twice_pair = twice + 2*offset
    weights = np.random.default_rng(2503).integers(-1,2,(n,k),dtype=np.int32)
    encoded = "\n".join("".join("-0+"[v+1] for v in line) for line in weights.tolist())+"\n"
    need(encoded.encode("ascii")==Path(__file__).with_name("coefficients.txt").read_bytes(), "fixture mismatch")
    # Nontrivial signed/zero weights have an exact packed representation.
    projected = twice @ weights.T
    projected_pair = twice_pair @ weights.T
    need(np.any(projected_pair != projected), "second bias has no effect")
    def transfer(x, dtype=torch.float32):
        return torch.from_numpy(x).to("cuda",dtype=dtype)
    def equal(y, z, scale=1):
        actual = y.cpu().float().numpy()
        need(np.array_equal(actual*scale,z), "different result")
        return sha256(np.asarray(actual,dtype="<f4").tobytes()).hexdigest()
    cases = []
    with torch.cuda.stream(torch.cuda.Stream()),torch.no_grad():
        need(torch.cuda.current_stream() != torch.cuda.default_stream(), "default stream")
        b = transfer(bias)
        extra = transfer(offset)
        w = transfer(weights)
        plan = inference.PreparedWeight.from_tensor(w)
        need(plan.backend == "triton", "unexpected engine")
        w.zero_()
        for compact in (False, True):
            for method in ("update_many","update_latest"):
                seed = transfer(base,torch.bfloat16)
                index = transfer(picked,torch.int64)
                batch = [transfer(x,torch.bfloat16) for x in updates]
                with writer.OwnedScatter(index,seed,compact_indices=compact) as state:
                    write = getattr(state,method)
                    bad = batch.copy()
                    bad[7] = batch[7].float()
                    reject(lambda:write(bad))
                    equal(state.snapshot(),base)
                    write(batch)
                    for f in batch:
                        f.fill_(0)
                    x = state.snapshot().float()
                    first = equal(x,expected)
                with compiler.Fixed.for_tensors("fma", x, b) as op:
                    reject(lambda:op(x,b[:-1]))
                    y = op(x,b)
                    second = equal(y,twice,2)
                reject(lambda:plan(y[:,:-1]))
                out = plan(y)
                final = equal(out,projected,2)
                with FmaThenBias.for_tensors(x,b,extra) as pair:
                    reject(lambda:pair(x,b,b))
                    reject(lambda:pair(x,b,extra[:-1]))
                    shifted = pair(x,b,extra)
                    fourth = equal(shifted,twice_pair,2)
                fifth = equal(plan(shifted),projected_pair,2)
                cases.append(dict(compact=compact,method=method,sha256=[first,second,final,fourth,fifth]))
    need(len({tuple(r["sha256"]) for r in cases})==1,"routes disagree")
    return dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                python=sys.version.split()[0],numpy=np.__version__,backend=plan.backend,
                shape=[m,k,n],frames=16,selection=len(picked),routes=cases,
                inputs_refused=20,post_write_values=4*m*k,row_values=8*m*k,final_values=8*m*n)


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1]).resolve())))
