"""Corrupt in-memory copies. Never modify source, raw measurements or any fitted model."""
from copy import deepcopy
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0,str(Path(__file__).resolve().parent))
import data as d
import metrics
from audit26 import verify


def main():
    def load(name):
        return json.loads((d.ROOT/'evidence'/name).read_bytes())
    plan = d.plan()
    report = load('byte_timing.json')
    fits = load('byte_fits.json')
    reference = load('byte_cpu.json')
    wheel = load('cuda.json')['wheel_sha256']
    verify(report,fits,reference,wheel)
    rejected = []

    def refuse(name,call):
        try:
            call()
        except ValueError:
            rejected.append(name)
        else:
            raise RuntimeError('escaped invalid case '+name)

    raw = (d.HERE/'plan.json').read_bytes()
    refuse('data fingerprint',lambda:d.pinned(b'wrong data',plan['data']['fit']['files'][0]['sha256']))
    refuse('altered design',lambda:d.pinned(raw+b' ',d.PIN))
    overlap = deepcopy(plan['data'])
    overlap['fit']['files'][0] = overlap['held_mpl']['files'][0]
    refuse('reused file',lambda:d.validate_files(overlap))
    refuse('cross-file window',lambda:d.window(b'123456789',1))
    refuse('negative start',lambda:d.window(b'123456789',-1))
    forged = deepcopy(fits)
    forged['optimized']['models']['compact']['sha256'] = '1'*64
    refuse('contradictory fit',lambda:verify(report,forged,reference,wheel))

    def mutation(name,change):
        copy = deepcopy(report)
        change(copy)
        refuse(name,lambda:verify(copy,fits,reference,wheel))

    def wide(r):
        return r['models']['wide']

    def target(r):
        return wide(r)['timing']['512']['packed_graph']

    mutation('wire identity',lambda r:wide(r)['wire'][0].update(wire='0'*64))
    mutation('wrong plan',lambda r:r.update(plan='1'*64))
    mutation('changed wheel',lambda r:r.update(wheel_sha256='f'*64))
    mutation('unsupported payload',lambda r:wide(r).update(packed_bytes=32))
    mutation('changed graph output',lambda r:wide(r)['quality']['packed_graph'].update(digest='1'*64))
    mutation('omitted timing',lambda r:target(r)['windows'].pop())
    mutation('partial interval',lambda r:target(r)['windows'][0].update(ns=199999999))
    mutation('missing latency counts',lambda r:target(r)['latency_ns_counts'].pop())
    mutation('mismatched input batch',lambda r:target(r)['windows'][1].update(last=-1))
    mutation('last prediction drift',lambda r:target(r)['windows'][4].update(error=0.9))
    mutation('changed order',lambda r:target(r)['windows'][3].update(position=-1))
    mutation('changed full loss',lambda r:wide(r)['quality']['packed']['domains']['held_numpy'].update(bits=1.0))
    mutation('wrong subgroup',lambda r:wide(r)['quality']['packed']['domains']['held_mpl'].update(novel_correct=4096))
    mutation('counterfeit speedup',lambda r:r['summary']['qualified_pairs']['1'].append('packed_graph/all'))
    mutation('missing route',lambda r:wide(r)['timing']['64'].pop('dense'))
    mutation('corrupt histogram',lambda r:target(r)['latency_ns_counts'][0].__setitem__(0,-1))

    # Changing both eager and graph observations, then recomputing the report,
    # must not let inflated accuracies escape independent count verification.
    for key in ('correct','novel_correct'):
        inflated = deepcopy(report)
        for route in ('packed','packed_graph'):
            inflated['models']['compact']['quality'][route]['domains']['held_mpl'][key] += 100
        inflated['summary'] = metrics.assess(plan,inflated)
        d.check(inflated['summary']['all_gates'] is True,'invalid accuracy control fixture')
        refuse('recomputed '+key,lambda:verify(inflated,fits,reference,wheel))

    # With no changes to the measured record, ensure a genuinely slow route
    # would fail its speed gate even when a report was honestly recomputed.
    slow = deepcopy(report)
    for window in target(slow)['windows']:
        window['ns'] *= 10000
    verdict = metrics.assess(plan,slow)
    d.check(not verdict['models']['wide']['gates']['rate_512']
            and not verdict['all_gates'],'slow execution escaped the service gate')
    slow['summary'] = verdict
    refuse('honestly recomputed failed gate',lambda:verify(slow,fits,reference,wheel))
    d.check(len(rejected)==25,'coverage count')
    print('PASS 25 invalid inputs or evidence mutations rejected, including recomputed failures')


if __name__=='__main__':
    main()
