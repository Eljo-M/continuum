"""Installed-model validation and sustained, balanced host-to-host timing."""
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys
from time import perf_counter_ns

import numpy as np
import torch
import torch.nn.functional as F
import continuum_nvfp4 as api

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import data as d
import metrics
import quality as q
from cpu_replay import encode


def prepared(weights):
    plan = api.PreparedWeight.from_tensor(weights)
    d.check(plan.backend=='triton','Triton required')
    payload = b''.join(t.cpu().numpy().tobytes() for t in plan.snapshot())
    plan.prepare_for_capture()
    decoded = q.unpack(payload,tuple(weights.shape))
    fingerprint = sha256(payload).hexdigest()
    try:
        d.pinned(payload[:-1]+bytes([payload[-1]^1]),fingerprint)
    except ValueError:
        pass
    else:
        raise RuntimeError('changed wire accepted')
    independent = encode(weights.cpu().numpy())
    changed = np.flatnonzero(np.frombuffer(payload,'u1')!=np.frombuffer(independent,'u1'))
    differences = [[int(i),independent[i],payload[i]] for i in changed[:16]]
    return plan,decoded,dict(bytes=len(payload),wire=fingerprint,encoder_diff_count=int(changed.size),
                             first_encoder_differences=differences,
                             decoded=d.fingerprint([decoded]),changed_wire_rejected=True)


def bodies(host):
    cpu = [torch.from_numpy(v) for v in host]
    gpu = [v.cuda() for v in cpu]
    first,w1,info1 = prepared(gpu[1])
    second,w2,info2 = prepared(gpu[3])

    def forward_dense(params,x):
        embedding,w,b,v,c = params
        flat = F.embedding(x.long(),embedding).flatten(1)
        return F.linear(F.relu(F.linear(flat,w,b)),v,c)

    def forward_packed(x):
        flat = F.embedding(x.long(),gpu[0]).flatten(1)
        return second(F.relu(first(flat)+gpu[2]))+gpu[4]

    return (dict(cpu=lambda x:forward_dense(cpu,x),dense=lambda x:forward_dense(gpu,x),
                 packed=forward_packed),[host[0],w1,host[2],w2,host[4]],[info1,info2])


def graph_call(fn,example):
    static = example.cuda()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):
            fn(static)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):
        output = fn(static)
    def invoke(x):
        static.copy_(x)
        graph.replay()
        return output.cpu().contiguous()
    return invoke


def callers(raw,example):
    return dict(cpu=lambda x:raw['cpu'](x).contiguous(),
                dense=lambda x:raw['dense'](x.cuda()).cpu().contiguous(),
                packed=lambda x:raw['packed'](x.cuda()).cpu().contiguous(),
                dense_graph=graph_call(raw['dense'],example),
                packed_graph=graph_call(raw['packed'],example))


def error(pred,ref):
    d.check(pred.dtype==torch.float32 and pred.device.type=='cpu' and
            tuple(pred.shape)==ref.shape and pred.is_contiguous(),'invalid CPU receipt')
    e = float(np.max(np.abs(pred.numpy()-ref)))
    d.check(np.isfinite(e),'nonfinite output')
    return e


def score(calls,context,labels,refs,novel):
    records = {}
    for name,run in calls.items():
        logits = torch.cat([run(batch) for batch in context.split(512)])
        e = error(logits,refs[name.startswith('packed')])
        array = logits.numpy()
        records[name] = dict(max_error=e,digest=d.fingerprint([array]),domains=q.stats(array,labels,novel))
    return records


def sustained(calls,context,refs,batch,spec):
    schedule = spec['timing']
    windows = {name:[] for name in calls}
    latency = {name:Counter() for name in calls}
    ring = context.split(batch)
    for name,fn in calls.items():
        for offset in range(schedule['warmups']):
            out = fn(ring[offset])
            target = refs[name.startswith('packed')][offset*batch:(offset+1)*batch]
            d.check(error(out,target)<=spec['gates']['max_abs_logit_error'],'warmup disagreement')
    torch.cuda.synchronize()
    minimum = schedule['min_window_ns']
    for number,permutation in enumerate(metrics.orders()):
        for position,name in enumerate(permutation):
            fn = calls[name]
            first = (number*13)%len(ring)
            index = first
            latencies = []
            receive = latencies.append
            torch.cuda.synchronize()
            clock = perf_counter_ns
            time0 = clock()
            while True:
                x = ring[index]
                start = clock()
                out = fn(x)
                finish = clock()
                receive(finish-start)
                if finish-time0>=minimum:
                    break
                index = (index+1)%len(ring)
            # The result of each GPU call reached CPU synchronously. Examine
            # the last tensor outside the window and preserve every latency.
            expected = refs[name.startswith('packed')][index*batch:(index+1)*batch]
            windows[name].append(dict(position=position,ns=finish-time0,queries=len(latencies),
                                       last=index,error=error(out,expected)))
            latency[name].update(latencies)
    return {name:dict(windows=windows[name],latency_ns_counts=sorted(latency[name].items()))
            for name in calls}


def measure_one(arrays,x,labels,novel,spec):
    raw,decoded,wire = bodies(arrays)
    refs = [q.reference(x,arrays),q.reference(x,decoded)]
    reference_stats = [q.stats(v,labels,novel) for v in refs]
    context = torch.from_numpy(x.copy())
    timings = {}
    check_calls = callers(raw,context[:512])
    scores = score(check_calls,context,labels,refs,novel)
    for batch in spec['inference']['batches']:
        current = check_calls if batch==512 else callers(raw,context[:batch])
        timings[str(batch)] = sustained(current,context,refs,batch,spec)
    dense = sum(a.nbytes for a in arrays)
    packed = sum(arrays[i].nbytes for i in (0,2,4))+sum(w['bytes'] for w in wire)
    d.check(np.array_equal(context.numpy(),x),'caller input changed')
    return dict(quality=scores,timing=timings,reference=reference_stats,wire=wire,
                dense_bytes=dense,packed_bytes=packed)


def main():
    spec = d.plan()
    d.check(Path(api.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()),'install wheel')
    torch.set_num_interop_threads(1)
    d.check(torch.get_num_threads()==torch.get_num_interop_threads()==1,'thread profile')
    d.check(torch.cuda.is_available() and torch.backends.cuda.matmul.fp32_precision in ('ieee','none')
            and torch.backends.mkldnn.matmul.fp32_precision in ('ieee','none'),'precision profile')
    with torch.inference_mode():
        first = api.PreparedWeight.from_tensor(torch.ones(16,32,device='cuda'))
        d.check(first.backend=='triton' and first(torch.ones(1,32,device='cuda')).sum().item()==512,
                'Triton compiler readiness')
        if '--probe' in sys.argv:
            print(json.dumps(dict(summary={'compiler_ready':True})))
            return
        fit = Path(sys.argv[1])
        meta,domains,x,labels,novel = q.inputs(spec,fit)
        report = dict(plan=d.PIN,fit=meta,domains=domains,models={},system=platform.system(),
                      python=platform.python_version(),torch=str(torch.__version__),cuda=torch.version.cuda,
                      triton=version('triton-windows'),gpu=torch.cuda.get_device_name(),
                      package=version('continuum-nvfp4'),cpu_threads=1,interop=1)
        for model in spec['fit']['models']:
            print('Testing',model['id'],file=sys.stderr,flush=True)
            arrays = q.weights(fit,model,meta)
            report['models'][model['id']] = measure_one(arrays,x,labels,novel,spec)
        report['summary'] = metrics.assess(spec,report)
    print(json.dumps(report,allow_nan=False))


if __name__=='__main__':
    main()
