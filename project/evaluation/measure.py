"""One pre-specified DEM fit, one complete holdout and a balanced latency experiment."""
from hashlib import sha256
from importlib.metadata import distribution, version
from io import BytesIO
import json
from pathlib import Path
import platform
import struct
import sys
from time import perf_counter_ns

import numpy as np
import torch
import continuum_nvfp4 as api

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(HERE.parent/'tests'))
import oracle
import protocol as rules
from protocol import check


def array_digest(a):
    return sha256(a.tobytes(order='C')).hexdigest()


def rejected(fn):
    try:
        fn()
    except ValueError:
        return True
    raise RuntimeError('negative control unexpectedly passed')


def baseline(a):
    # Compute by indexing the four surrounding anchors explicitly in NumPy.
    cells = []
    for r in range(4):
        for c in range(4):
            cells.append(a[:, r:r+2,c:c+2].mean(axis=(1,2), dtype=np.float64))
    return np.stack(cells,axis=1)


def fit(tiles):
    x = tiles[:,:,::2,::2].reshape(-1,5,5).astype('<f8')
    target = tiles[:,:,1::2,1::2].reshape(-1,16).astype('<f8')
    check(x.shape==(1254,5,5) and target.shape==(1254,16), 'train footprint')
    features = x.reshape(-1,25) - x.mean(axis=(1,2))[:,None]
    residual = target-baseline(x)
    gram = features.T @ features
    lam = 0.02 * np.trace(gram) / 25
    w = np.linalg.solve(gram + lam*np.eye(25),features.T @ residual).T
    return np.ascontiguousarray(w,dtype='<f4'),float(lam)


def task_inputs(plan):
    source = plan['source']
    check(version(source['distribution'])==source['version'], 'data distribution version')
    payload = distribution(source['distribution']).locate_file(source['member']).read_bytes()
    rules.pinned(payload,source['sha256'])
    with np.load(BytesIO(payload),allow_pickle=False) as archive:
        dem = archive[source['key']]
    check(dem.shape==(344,403) and dem.dtype==np.dtype('<i2'), 'grid format')
    tiles = dem[:342,:396].reshape(38,9,44,9).transpose(0,2,1,3)
    train,test = rules.split()
    rules.split_check(train,test)
    # Copy only the fitting region before opening test anchors or any target.
    weights,lam = fit(tiles[:,:33].copy())
    test_x = np.ascontiguousarray(tiles[:,34:,::2,::2].reshape(-1,5,5))
    check(test_x.shape==(380,5,5), 'test footprint')
    return tiles,weights,lam,test_x


def query(anchors, device, matmul):
    x = anchors.to(device=device,dtype=torch.float32)
    estimate = ((x[:,:-1,:-1] + x[:,1:,:-1] + x[:,:-1,1:] + x[:,1:,1:]) * 0.25).flatten(1)
    flat = x.flatten(1)
    result = estimate + matmul(flat-flat.mean(dim=1,keepdim=True))
    return result.to('cpu').contiguous()


def scalar_reference(weights):
    packed = oracle.encode(weights.ravel())
    p,s,g = packed
    decoded = oracle.decoded(np.frombuffer(p,'u1'),np.frombuffer(s,'u1'),
                             struct.unpack('<f',g)[0],weights.shape)
    return packed,decoded


def execute(anchors, weights, plan):
    cpu_weights = torch.from_numpy(weights)
    gpu_weights = cpu_weights.cuda()
    packed = api.PreparedWeight.from_tensor(gpu_weights)
    check(packed.backend=='triton', 'a real Triton plan is required')
    actual = tuple(t.cpu().numpy().tobytes() for t in packed.snapshot())
    independent,decoded = scalar_reference(weights)
    check(actual==independent and tuple(map(len,actual))==(200,25,4), 'wire oracle disagreement')
    calls = dict(cpu_fp32=('cpu',lambda x: x @ cpu_weights.T),
                 cuda_fp32=('cuda',lambda x: x @ gpu_weights.T),
                 cuda_packed=('cuda',packed))
    src = torch.from_numpy(anchors.copy())
    predictions,hashes = {},{}
    for name,(device,fn) in calls.items():
        for _ in range(plan['measurement']['warmup_per_route']):
            y = query(src,device,fn)
        torch.cuda.synchronize()
        check(tuple(y.shape)==(380,16) and y.device.type=='cpu' and y.dtype==torch.float32,
              'bad result shape or type')
        predictions[name] = y.numpy().copy()
        hashes[name] = array_digest(predictions[name])

    timings = {name:[] for name in calls}
    for order in rules.schedule():
        for name in order:
            device,fn = calls[name]
            if device=='cuda':
                torch.cuda.synchronize()
            t0 = perf_counter_ns()
            y = query(src,device,fn)
            if device=='cuda':
                torch.cuda.synchronize()
            duration = perf_counter_ns()-t0
            timings[name].append(duration)
            check(array_digest(y.numpy()) == hashes[name], 'a timed result changed')
    check(np.array_equal(src.numpy(),anchors), 'source changed')
    packed_summary = dict(backend=packed.backend, sha256=sha256(b''.join(actual)).hexdigest(),
                          dense_bytes=weights.nbytes, packed_bytes=sum(map(len,actual)),
                          scalar_encoding_equal=True, decoded_sha256=array_digest(decoded))
    return predictions,hashes,timings,decoded,packed_summary


def by_band(prediction,truth,plan):
    error = prediction.astype('f8')-truth.astype('f8')
    bands = []
    for begin,end in plan['split']['test_bands_rows']:
        e = error[10*begin:10*end]
        bands.append(dict(count=int(e.size), sse=float(np.sum(e*e)),
                          sae=float(np.sum(abs(e))), max_abs=float(np.max(abs(e))),
                          within5=int(np.count_nonzero(abs(e)<=5))))
    return bands


def compare(observed,truth):
    return float(np.max(np.abs(observed.astype('f8')-truth)))


def controls(plan, report, predictions, expected, truth):
    train,test = rules.split()
    corrupted = bytearray((HERE/'plan.json').read_bytes())
    corrupted[0] ^= 1
    digest = plan['source']['sha256']
    altered_digest = ('1' if digest[0]!='1' else '0')+digest[1:]
    source = plan['source']
    raw = distribution(source['distribution']).locate_file(source['member']).read_bytes()
    wrong = predictions['cuda_packed'].copy()
    wrong[0,0] += 1.0
    shifted = np.roll(predictions['cuda_packed'],190,axis=0)
    error = rules.quality(by_band(shifted,truth,plan))['rmse']
    slow = rules.summarize(plan, report['bands'], report['timings_ns']|{'cuda_packed':[10**9]*30},
                           report['max_abs_vs_reference'])['gates']
    return dict(overlap_rejected=rejected(lambda:rules.split_check(train+[test[0]],test)),
                buffer_rejected=rejected(lambda:rules.split_check(train+[(0,33)],test)),
                data_fingerprint_rejected=rejected(lambda:rules.pinned(raw,altered_digest)),
                plan_fingerprint_rejected=rejected(lambda:rules.pinned(corrupted,rules.PIN)),
                altered_prediction_max_abs=compare(wrong,expected),
                shifted_prediction_rmse=error,
                slow_median_rejected=not slow['absolute_throughput'])


def main():
    plan = rules.load_plan()
    check(Path(api.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()), 'expected installed wheel')
    check(torch.cuda.is_available() and sys.byteorder=='little','CUDA and little endian required')
    torch.set_num_interop_threads(1)
    check(torch.get_num_threads()==torch.get_num_interop_threads()==1,'thread limits')
    check(torch.backends.cuda.matmul.fp32_precision in ('none','ieee') and
          torch.backends.mkldnn.matmul.fp32_precision in ('none','ieee'), 'reduced arithmetic')
    with torch.inference_mode():
        # Check the native compiler and device with constants before opening the dataset.
        probe = api.PreparedWeight.from_tensor(torch.ones((16,25),device='cuda'))
        check(probe.backend=='triton' and torch.all(probe(torch.ones((1,25),device='cuda'))==25).item(),
              'Triton readiness')
        tiles,w,lam,x = task_inputs(plan)
        pred,hashes,timings,decoded,packed = execute(x,w,plan)
    # Open all held-out labels after training, packing and every timed call.
    y = np.ascontiguousarray(tiles[:,34:,1::2,1::2].reshape(-1,16))
    base = baseline(x)
    centered = x.reshape(-1,25).astype('f8')-x.mean(axis=(1,2))[:,None]
    dense_ref = base+centered @ w.astype('f8').T
    packed_ref = base+centered @ decoded.astype('f8').T
    deviations = {name:compare(v,packed_ref if name=='cuda_packed' else dense_ref)
                  for name,v in pred.items()}
    bands = {name:by_band(v,y,plan) for name,v in (pred|{'four_corner':base}).items()}
    report = dict(plan_sha256=rules.PIN, data_sha256=plan['source']['sha256'],
                  package=version('continuum-nvfp4'), python=platform.python_version(),
                  mode='optimized' if sys.flags.optimize else 'normal',
                  torch=str(torch.__version__), numpy=np.__version__, cuda=str(torch.version.cuda),
                  accelerator=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
                  torch_threads=[torch.get_num_threads(),torch.get_num_interop_threads()],
                  system=platform.system(), arch=platform.machine(), train_count=1254, holdout_count=380,
                  fit_lambda=lam, weight_sha256=array_digest(w), anchor_sha256=array_digest(x),
                  target_sha256=array_digest(y), prediction_sha256=hashes, encoding=packed,
                  bands=bands, timings_ns=timings, max_abs_vs_reference=deviations,
                  summary=rules.summarize(plan,bands,timings,deviations))
    report['controls'] = controls(plan,report,pred,packed_ref,y)
    print(json.dumps(report, allow_nan=False))


if __name__ == '__main__':
    main()
