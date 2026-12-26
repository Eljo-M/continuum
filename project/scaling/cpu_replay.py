"""CPU-only independent encoding and prediction reference over the saved fit files."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import data as d
import quality as q


def nearest(values,table):
    # Split each interval exactly at the midpoint. An even code wins an exact tie.
    cuts = (table[:-1]+table[1:])*np.float32(0.5)
    code = np.searchsorted(cuts,values,side='left')
    tied = (code<len(cuts)) & (values==cuts[np.minimum(code,len(cuts)-1)])
    return (code+(tied & ((code%2)==1))).astype('u1')


def encode(w):
    fp8 = np.asarray([b/512 if b<8 else (8+b%8)*2.**(b//8-10) for b in range(127)],'<f4')
    fp4 = np.asarray([0.,.5,1.,1.5,2.,3.,4.,6.],'<f4')
    peak = np.max(np.abs(w))
    g = np.float32(float(peak)/2688.)
    d.check(g>2.**-116 and w.size%16==0, 'only ordinary aligned weights in this task')
    groups = w.reshape(-1,16)
    maxima = np.max(abs(groups),axis=1)
    scales = nearest(maxima/(np.float32(6)*g),fp8)
    steps = fp8[scales]*g
    inv = np.divide(np.float32(1),steps,out=np.zeros_like(steps),where=steps>0)
    chunks = []
    for start in range(0,len(groups),8192):
        block = groups[start:start+8192]
        magnitude = nearest(abs(block*inv[start:start+8192,None]),fp4)
        bits = magnitude+(np.signbit(block).astype('u1')*8)
        chunks.append((bits[:,::2]+bits[:,1::2]*16).tobytes())
    return b''.join(chunks)+scales.tobytes()+g.tobytes()


def evaluate(folder):
    plan = d.plan()
    meta,domains,x,y,novel = q.inputs(plan,folder)
    report = dict(plan=d.PIN,fit=meta,domains=domains,models={})
    for model in plan['fit']['models']:
        arrays = q.weights(folder,model,meta)
        decoded = arrays.copy()
        wire = []
        for index in (1,3):
            buf = encode(arrays[index])
            decoded[index] = q.unpack(buf,arrays[index].shape)
            wire.append(dict(wire=sha256(buf).hexdigest(),bytes=len(buf),
                             decoded=d.fingerprint([decoded[index]])))
        reference = [q.stats(q.reference(x,weights),y,novel) for weights in (arrays,decoded)]
        report['models'][model['id']] = dict(wire=wire,reference=reference)
    return report


if __name__=='__main__':
    d.check(len(sys.argv)==3,'supply the fit directory and a new external JSON path')
    out = Path(sys.argv[2]).resolve()
    d.check(not out.is_relative_to(d.ROOT) and not out.exists(),'new external destination required')
    result = evaluate(Path(sys.argv[1]))
    with out.open('x',encoding='utf8',newline='\n') as f:
        print(json.dumps(result,indent=2,sort_keys=True,allow_nan=False),file=f)
    print('Evaluated two independent scalar-codebook encodings and both FP64 references.')
