"""Read-only consistency checks. No CUDA, Torch, NumPy or external package imports."""
import json
import math
import re

import data as d
from data import check
import metrics

PREVIOUS = '710b52eca9e2bdce563bb7e38d9b92da7c797e12bcf96e04a110917fa1ab3f27'
HEX = re.compile('[0-9a-f]{64}')


def previous():
    payload = (d.ROOT/'evidence/release25.json').read_bytes()
    d.pinned(payload,PREVIOUS)
    for path,digest in json.loads(payload).items():
        if path!='check_release.py':
            d.pinned((d.ROOT/path).read_bytes(),digest)


def verify(result,fits,cpu,wheel):
    spec = d.plan()
    check(result['wheel_sha256']==wheel and result['plan']==cpu['plan']==d.PIN and
          result['package']=='0.24.0rc1' and result['cpu_threads']==result['interop']==1 and
          result['torch']=='2.11.0+cu128' and result['triton']=='3.6.0.post26' and
          '5060' in result['gpu'],'installed runtime provenance')
    check(result['fit']==cpu['fit']==fits['normal']==fits['optimized']
          and fits['normal']['plan']==d.PIN and HEX.fullmatch(result['fit']['samples']),
          'repeated fitting disagrees')
    check(result['domains']==cpu['domains'] and set(cpu['domains'])==set(d.DOMAINS),
          'data populations')
    for domain,seen in zip(d.DOMAINS,(1544,1093)):
        r = result['domains'][domain]
        check(r['held_out']==4096 and r['seen_context']==seen and r['novel_context']==4096-seen
              and HEX.fullmatch(r['sha256']),'holdout population')
    totals = dict(windows=0,queries=0,contexts=0,ns=0)
    maximum = 0.
    for model in spec['fit']['models']:
        name = model['id']
        r = result['models'][name]
        reference = cpu['models'][name]
        info = result['fit']['models'][name]
        e,h = model['embedding'],model['hidden']
        dense = [8*e*h,h*256]
        other = 256*e+h+256
        check(info['parameter_count']==sum(dense)+other and
              0 < info['loss_last16'] < info['loss_first16'] and HEX.fullmatch(info['sha256']),
              'training result')
        check(r['dense_bytes']==4*(sum(dense)+other) and
              r['packed_bytes']==sum(dense)*9//16+8+4*other and
              len(r['wire'])==len(reference['wire'])==2,'parameter accounting')
        for wire,n,scalar in zip(r['wire'],dense,reference['wire']):
            check(wire['bytes']==n*9//16+4 and wire['changed_wire_rejected'] is True
                  and HEX.fullmatch(wire['wire']) and HEX.fullmatch(wire['decoded'])
                  and wire==(scalar|{'changed_wire_rejected':True, 'encoder_diff_count':0,
                                     'first_encoder_differences':[]}), 'independent encoding')
        check(r['reference']==reference['reference'] and len(r['reference'])==2,'independent FP64')
        check(r['quality']['dense']==r['quality']['dense_graph'] and
              r['quality']['packed']==r['quality']['packed_graph'],
              'graph replay disagrees with eager outputs')
        for route,score in r['quality'].items():
            check(HEX.fullmatch(score['digest']) and set(score['domains'])==set(d.DOMAINS),'logit coverage')
            truth = r['reference'][int(route.startswith('packed'))]
            for group in d.DOMAINS:
                err = score['max_error']
                maximum = max(maximum,err)
                # This frozen run matched both FP64 counts exactly. A small
                # numerical tolerance alone cannot establish argmax equality.
                for key in ('correct','novel_correct'):
                    observed = score['domains'][group][key]
                    check(type(observed) is int and observed==truth[group][key],
                          'accuracy count differs from the independent reference')
                for key,count in [('bits',4096),('novel_bits',result['domains'][group]['novel_context'])]:
                    # log-softmax changes by at most twice the maximum absolute logit error.
                    check(abs(score['domains'][group][key]-truth[group][key]) / count <=
                          2*err/math.log(2)+1e-10,'loss incompatible with logit error bound')
        for batch,paths in r['timing'].items():
            for path in paths.values():
                for w in path['windows']:
                    totals['windows'] += 1
                    totals['queries'] += w['queries']
                    totals['contexts'] += int(batch)*w['queries']
                    totals['ns'] += w['ns']
    summary = metrics.assess(spec,result)
    check(summary==result['summary'],'reported metrics, gate outcome or paired speed claim changed')
    check(summary['all_gates'] is True,'a required release gate failed')
    check(totals['windows']==300 and totals['ns']>=60_000_000_000,'sustained window count')
    return totals,maximum


def review(read,wheel):
    previous()
    report = read('evidence/byte_timing.json')
    totals,error = verify(report,read('evidence/byte_fits.json'),read('evidence/byte_cpu.json'),wheel)
    print('Byte models, %d queries, %d windows, %.3f s. Max logit error %.3g.'
          % (totals['queries'],totals['windows'],totals['ns']/1e9,error))
    print('Measured gates',report['summary']['all_gates'],'Matched wins',
          report['summary']['qualified_pairs'])
