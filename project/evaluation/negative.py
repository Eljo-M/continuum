"""Read-only mutation tests on copies of the recorded measurement."""
from copy import deepcopy
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from protocol import check, load_plan, split, split_check, summarize
from review import validate


def main():
    plan = load_plan()
    source = json.loads((HERE.parent/'evidence/terrain.json').read_bytes())
    wheel = json.loads((HERE.parent/'evidence/cuda.json').read_bytes())['wheel_sha256']
    validate(source,'normal',wheel,plan)
    rejects = []

    def rejected(name,call):
        try:
            call()
        except ValueError:
            rejects.append(name)
        else:
            raise RuntimeError('mutation escaped '+name)

    def alter(name, update):
        record = deepcopy(source)
        update(record)
        rejected(name,lambda:validate(record,'normal',wheel,plan))

    alter('wrong plan',lambda x:x.update(plan_sha256='0'*64))
    alter('wrong data',lambda x:x.update(data_sha256='0'*64))
    alter('wrong wheel',lambda x:x.update(wheel_sha256='0'*64))
    alter('missing band',lambda x:x['bands']['cuda_packed'].pop())
    alter('invalid timing',lambda x:x['timings_ns']['cpu_fp32'].__setitem__(0,-1))
    alter('omitted slow query',lambda x:x['timings_ns']['cuda_packed'].remove(
        max(x['timings_ns']['cuda_packed'])))
    alter('invented speedup',lambda x:x['summary'].update(faster_than_both=True))
    alter('opposite comparison',lambda x:x['summary']['paired_wins'].update(cpu_fp32=30))
    alter('falsified count',lambda x:x['bands']['cuda_fp32'][0].update(within5=9999))
    alter('missing reference',lambda x:x['max_abs_vs_reference'].pop('cuda_packed'))
    alter('bad spatial control',lambda x:x['controls'].update(shifted_prediction_rmse=1.0))
    train,test = split()
    rejected('spatial overlap',lambda:split_check(train+[test[0]],test))
    rejected('buffer use',lambda:split_check(train+[(21,33)],test))

    # Exercise the actual gate functions, including a numerically accurate
    # but slow route and a fast route whose output is wrong by one unit.
    for label,key in [('slow','absolute_throughput'),('drift','reference_agreement'),
                      ('bad hit count','packed_hit_delta'),('poor reconstruction','packed_rmse_vs_fp32')]:
        r = deepcopy(source)
        if label=='slow':
            r['timings_ns']['cuda_packed'] = [1_000_000_000]*30
        elif label=='drift':
            r['max_abs_vs_reference']['cuda_packed'] = 1.0
        elif label=='bad hit count':
            r['bands']['cuda_packed'][0]['within5'] = 0
        else:
            for b in r['bands']['cuda_packed']:
                b['sse'] *= 4
                b['sae'] *= 2
                b['max_abs'] *= 2
        r['summary'] = summarize(plan,r['bands'],r['timings_ns'],r['max_abs_vs_reference'])
        check(r['summary']['gates'][key] is False and r['summary']['all_gates'] is False, label)
        rejected(label,lambda:validate(r,'normal',wheel,plan))
    check(len(rejects)==17,'test count')
    print('PASS',len(rejects),'measurement mutations and input controls rejected')


if __name__=='__main__':
    main()
