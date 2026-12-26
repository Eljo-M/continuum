"""Fit both frozen byte classifiers on the CPU without opening test source files."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parent))
import data as d


def fit_model(rows,settings,model):
    torch.manual_seed(settings['seed'])
    E,H = model['embedding'],model['hidden']
    net = nn.Sequential(nn.Embedding(256,E),nn.Flatten(),nn.Linear(8*E,H),nn.ReLU(),nn.Linear(H,256))
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01, foreach=False)
    losses = []
    for batch in rows:
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(net(batch[:,:8]),batch[:,8])
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    params = [p.detach().numpy().copy() for p in net.parameters()]
    d.check(np.isfinite(losses).all() and len(losses)==192, 'nonfinite fit')
    return params, dict(sha256=d.fingerprint(params), parameter_count=sum(p.size for p in params),
                        loss_first16=float(np.mean(losses[:16])),loss_last16=float(np.mean(losses[-16:])))


def main():
    d.check(len(sys.argv)==2,'supply a new external directory for the fit')
    dst = Path(sys.argv[1]).resolve()
    d.check(not dst.is_relative_to(d.ROOT) and not dst.exists(),'new external fit directory required')
    spec = d.plan()
    d.check(torch.__version__=='2.11.0+cu128' and np.__version__=='2.3.5','unexpected runtime')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    raw,_ = d.split_train(spec)
    rows = torch.frombuffer(bytearray(raw),dtype=torch.uint8).long().reshape(192,256,9)
    dst.mkdir()
    meta = dict(plan=d.PIN,samples=sha256(raw).hexdigest(),models={})
    for m in spec['fit']['models']:
        params,summary = fit_model(rows,spec['fit'],m)
        np.savez(dst/(m['id']+'.npz'),*params)
        meta['models'][m['id']] = summary
        print(m['id'],summary,flush=True)
    (dst/'fit.json').write_text(json.dumps(meta,sort_keys=True,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    main()
