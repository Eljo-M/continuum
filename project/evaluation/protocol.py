"""Pure Python definitions shared by the offline evaluator and read-only release review."""
from hashlib import sha256
from itertools import permutations
import json
import math
from pathlib import Path
from statistics import median

PIN = 'cc4f795d7c2ce561496e2682eba63624d830f4a364a04ca79ef3f9cf0e075877'
HERE = Path(__file__).resolve().parent
ROUTES = ('cpu_fp32','cuda_fp32','cuda_packed')
N = 6080


def check(condition, label):
    if not condition:
        raise ValueError(label)


def pinned(data, digest):
    check(sha256(data).hexdigest()==digest, 'incorrect fingerprint')


def load_plan():
    payload = (HERE/'plan.json').read_bytes()
    pinned(payload,PIN)
    return json.loads(payload)


def split():
    train = [(r,c) for r in range(38) for c in range(33)]
    test = [(r,c) for r in range(38) for c in range(34,44)]
    return train,test


def split_check(train,test):
    check(not set(train).intersection(test), 'tile overlap')
    check(all(c < 33 for _,c in train) and all(c>=34 for _,c in test), 'buffer violation')
    check((train,test)==split(), 'unexpected tile identities or order')


def schedule():
    return list(permutations(ROUTES))*5


def rates(times):
    check(len(times)==30 and all(type(t) is int and t>0 for t in times), 'invalid timing vector')
    return dict(median_us=median(times)/1000, p95_us=sorted(times)[28]/1000,
                cells_per_second=N*1e9/median(times))


def quality(stats):
    check([r['count'] for r in stats]==[1280]*4+[960], 'incorrect spatial partition')
    check(all(type(r['within5']) is int and 0<=r['within5']<=r['count']
              and 0<=r['sae'] and r['sae']**2 <= r['sse']*r['count']+1e-6
              and r['sse'] <= r['max_abs']**2*r['count']+1e-6 and r['max_abs'] >= 0
              for r in stats), 'bad spatial errors')
    return dict(rmse=math.sqrt(math.fsum(r['sse'] for r in stats)/N),
                mae=math.fsum(r['sae'] for r in stats)/N,
                within5=sum(r['within5'] for r in stats)/N)


def summarize(plan, bands, timings, deviations):
    settings = plan['gates']
    check(set(bands)=={'four_corner',*ROUTES} and set(timings)==set(deviations)==set(ROUTES),
          'missing registered route')
    q = {name:quality(bands[name]) for name in ('four_corner',*ROUTES)}
    t = {name:rates(timings[name]) for name in ROUTES}
    ref,packed = q['cuda_fp32'],q['cuda_packed']
    relative = packed['rmse']/ref['rmse']
    baseline = packed['rmse']/q['four_corner']['rmse']
    hit_delta = packed['within5']-ref['within5']
    throughput = t['cuda_packed']['cells_per_second']
    ratios = {n:throughput/t[n]['cells_per_second'] for n in ROUTES[:-1]}
    wins = {n:sum(p < b for p,b in zip(timings['cuda_packed'],timings[n]))
            for n in ROUTES[:-1]}
    gates = dict(
        packed_rmse_vs_fp32=relative<=settings['max_packed_rmse_ratio_vs_cuda_fp32'],
        packed_rmse_vs_baseline=baseline<=settings['max_packed_rmse_ratio_vs_four_corner'],
        packed_hit_delta=hit_delta>=settings['min_packed_fraction_within_5_minus_cuda_fp32'],
        reference_agreement=all(0<=v<=settings['max_abs_prediction_error_vs_decoded_reference']
                                for v in deviations.values()),
        absolute_throughput=throughput>=settings['min_packed_median_cells_per_second'],
        relative_throughput=ratios['cuda_fp32']>=settings['min_packed_median_rate_ratio_vs_cuda_fp32'])
    return dict(quality=q, throughput=t, median_rate_ratios=ratios, paired_wins=wins,
                packed_rmse_ratio_vs_fp32=relative, packed_rmse_ratio_vs_baseline=baseline,
                hit_fraction_delta=hit_delta, gates=gates, all_gates=all(gates.values()),
                faster_than_both=all(ratios[n]>1 and wins[n]>=24 for n in ROUTES[:-1]))
