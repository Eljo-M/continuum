"""Pinned local source-byte task. Read bundled library samples without executing their contents."""
from hashlib import sha256
from importlib.metadata import distribution
import json
from pathlib import Path

PIN = 'f5188bbec2df2454dc2117c95922d013f4d80c5085d27c061c01afab260ef8bb'
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DOMAINS = ['held_mpl','held_numpy']


def check(ok, message):
    if not ok:
        raise ValueError(message)


def pinned(payload, digest):
    check(sha256(payload).hexdigest()==digest, 'fingerprint mismatch')


def validate_files(groups):
    rows = [r for g in groups.values() for r in g['files']]
    check(len(rows)==len({r['member'] for r in rows})==len({r['sha256'] for r in rows})==19,
          'file overlap')


def plan():
    raw = (HERE/'plan.json').read_bytes()
    pinned(raw,PIN)
    result = json.loads(raw)
    validate_files(result['data'])
    return result


def read_group(spec, key):
    meta = spec['data'][key]
    d = distribution(meta['package'])
    check(d.version==meta['version'], 'installed version changed')
    records = []
    for r in meta['files']:
        payload = d.locate_file(r['member']).read_bytes().replace(b'\r\n',b'\n')
        pinned(payload,r['sha256'])
        check(len(payload)==r['length'], 'size mismatch')
        records.append(payload)
    return records


def window(raw, i):
    check(0<=i<=len(raw)-9,'file boundary crossed')
    return raw[i:i+9]


def split_train(spec):
    import numpy as np
    from bisect import bisect_right
    from itertools import accumulate
    raw = read_group(spec,'fit')
    edges = [0,*accumulate(len(a)-8 for a in raw)]
    fit = spec['fit']
    ids = np.random.default_rng(fit['seed']).integers(0, edges[-1],size=fit['steps']*fit['batch'])
    def locate(i):
        file = bisect_right(edges,i)-1
        return window(raw[file],i-edges[file])
    return b''.join(locate(int(i)) for i in ids),raw


def holdout(spec,domain):
    return b''.join(window(raw,j*(len(raw)-9)//2047)
                    for raw in read_group(spec,domain) for j in range(2048))


def fingerprint(arrays):
    h = sha256()
    for item in arrays:
        h.update(item.tobytes())
    return h.hexdigest()
