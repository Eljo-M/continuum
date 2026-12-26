"""File-disjoint examples, full-support metrics and independent FP64 reference."""
from hashlib import sha256
import json

import numpy as np

from data import DOMAINS, PIN, check, fingerprint, holdout, split_train


def inputs(spec,fit):
    samples,files = split_train(spec)
    meta = json.loads((fit/'fit.json').read_bytes())
    check(meta['plan']==PIN and meta['samples']==sha256(samples).hexdigest(), 'fit sample mismatch')
    observed = {samples[i:i+8] for i in range(0,len(samples),9)}
    counts = np.bincount(np.frombuffer(b''.join(files),'u1'),minlength=256).astype('f8')+1.
    prior = -np.log2(counts/counts.sum())
    rows, masks = [], []
    details = {}
    for domain in DOMAINS:
        raw = holdout(spec,domain)
        matrix = np.frombuffer(raw,'u1').reshape(4096,9)
        rows.append(matrix)
        unseen = np.array([raw[i:i+8] not in observed for i in range(0,len(raw),9)])
        masks.append(unseen)
        reused = int((~unseen).sum())
        details[domain] = dict(sha256=sha256(raw).hexdigest(),held_out=4096,
                               seen_context=reused, novel_context=4096-reused,
                               unigram_bpc=float(prior[matrix[:,8]].mean()))
    # Even positions are held-out Matplotlib. Odd positions are held-out NumPy.
    mixed = np.stack(rows,axis=1).reshape(-1,9)
    return meta,details,mixed[:,:8].copy(),mixed[:,8].astype('i8'),np.stack(masks,axis=1).ravel()


def weights(fit,model,meta):
    with np.load(fit/(model['id']+'.npz'),allow_pickle=False) as archive:
        arrays = [archive[f'arr_{i}'] for i in range(5)]
    E,H = model['embedding'],model['hidden']
    check([v.shape for v in arrays]==[(256,E),(H,8*E),(H,),(256,H),(256,)],'parameter shape')
    check(all(v.dtype==np.dtype('<f4') and np.isfinite(v).all() for v in arrays), 'non-FP32 fit')
    check(fingerprint(arrays)==meta['models'][model['id']]['sha256'], 'fit fingerprint')
    return arrays


def unpack(raw,shape):
    """Interpret packed records with independent indexed lookups on the CPU."""
    n = shape[0]*shape[1]
    check(n%16==0 and len(raw)==n//2+n//16+4,'wire extent')
    payload = np.frombuffer(raw,'u1',count=n//2)
    scales = np.frombuffer(raw,'u1',count=n//16,offset=n//2)
    check(scales.max()<=126,'finite scales')
    global_scale = np.frombuffer(raw,'<f4',count=1,offset=len(raw)-4)[0]
    check(np.isfinite(global_scale) and global_scale>0,'global scale')
    fp8 = np.array([b/512 if b<8 else (8+b%8)*2.**(b//8-10) for b in range(127)],'<f4')
    block = fp8[scales]*global_scale
    magnitude = [0.,.5,1.,1.5,2.,3.,4.,6.]
    fp4 = np.asarray(magnitude+[-v for v in magnitude],'<f4')
    flat = np.empty(n,'<f4')
    flat[::2] = fp4[payload%16]
    flat[1::2] = fp4[payload//16]
    flat.reshape(-1,16)[:] *= block[:,None]
    return flat.reshape(shape)


def reference(x,arrays):
    embedding,w1,b1,w2,b2 = [v.astype('f8') for v in arrays]
    out = np.empty((len(x),256),dtype='f8')
    for start in range(0,len(x),256):
        features = embedding[x[start:start+256]].reshape(256,-1)
        hidden = np.maximum(0.,features @ w1.T+b1)
        out[start:start+256] = hidden @ w2.T+b2
    return out


def stats(logits,labels,novel):
    a = logits.astype('f8')
    check(a.shape==(8192,256) and np.isfinite(a).all(),'non-finite or missing logits')
    centered = a-a.max(axis=1,keepdims=True)
    bits = (np.log(np.exp(centered).sum(axis=1))-centered[np.arange(len(a)),labels])/np.log(2.)
    hits = (a.argmax(axis=1)==labels)
    return {key:dict(correct=int(hits[i::2].sum()), bits=float(bits[i::2].sum()),
                     novel_correct=int(hits[i::2][novel[i::2]].sum()),
                     novel_bits=float(bits[i::2][novel[i::2]].sum()))
            for i,key in enumerate(DOMAINS)}
