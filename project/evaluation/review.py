"""Validate measured hardware and task evidence without importing dependencies."""
from hashlib import sha256
import json
from pathlib import Path
import re
from protocol import PIN, ROUTES, check, load_plan, pinned, summarize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PRIOR = '0997f8b5d9072565f38a9078718333cbf08259c069fcdbf8a1588352daafdbf7'
HEX = re.compile(r'[0-9a-f]{64}')


def previous():
    raw = (ROOT/'evidence/release24.json').read_bytes()
    pinned(raw,PRIOR)
    for file,digest in json.loads(raw).items():
        if file=='check_release.py':
            continue
        pinned((ROOT/file).read_bytes(),digest)


def validate(record,mode,wheel,plan):
    check(record['mode']==mode and record['wheel_sha256']==wheel and
          record['plan_sha256']==PIN and record['data_sha256']==plan['source']['sha256'],
          'mode, wheel, plan or dataset')
    check(record['train_count']==1254 and record['holdout_count']==380 and
          record['torch_threads']==[1,1] and record['capability']==[12,0] and
          record['torch']=='2.11.0+cu128' and record['numpy']=='2.3.5' and
          record['package']=='0.24.0rc1', 'runtime or data extent')
    enc = record['encoding']
    check(enc['backend']=='triton' and enc['scalar_encoding_equal'] is True and
          (enc['dense_bytes'],enc['packed_bytes'])==(1600,229), 'packed wire or backend')
    labels = [record[k] for k in ('anchor_sha256','target_sha256','weight_sha256')]
    labels += list(record['prediction_sha256'].values()) + [enc['sha256'],enc['decoded_sha256']]
    check(set(record['prediction_sha256'])==set(ROUTES) and
          all(HEX.fullmatch(x) for x in labels) and len(set(labels))==len(labels), 'fingerprints')
    expected = summarize(plan, record['bands'], record['timings_ns'], record['max_abs_vs_reference'])
    check(expected==record['summary'] and expected['all_gates'] is True and
          expected['faster_than_both'] is False, 'reported trial conclusion does not reproduce')
    controls = record['controls']
    check(all(controls[k] is True for k in ('overlap_rejected','buffer_rejected',
          'data_fingerprint_rejected','plan_fingerprint_rejected','slow_median_rejected')),
          'negative controls')
    check(controls['altered_prediction_max_abs']>plan['gates']['max_abs_prediction_error_vs_decoded_reference']
          and controls['shifted_prediction_rmse']>2*expected['quality']['four_corner']['rmse'],
          'corrupted prediction controls')
    return expected


def review(read,wheel):
    previous()
    plan = load_plan()
    first = read('evidence/terrain.json')
    second = read('evidence/terrain_repeat.json')
    primary = validate(first,'normal',wheel,plan)
    validate(second,'optimized',wheel,plan)
    check({k for k in first if first[k]!=second[k]}=={'mode','timings_ns','summary'} and
          first.keys()==second.keys(), 'additional rerun differences')
    reference = read('evidence/refit.json')
    check(reference['matching_weights'] is True and reference['matching_wire'] is True and
          reference['matching_regions']==20 and reference['weight_count']==400 and
          reference['wire_bytes']==229 and reference['training_patches']==1254 and
          reference['test_patches']==380, 'independent refit counts')
    for name in ('four_corner', *ROUTES):
        tolerance = first['max_abs_vs_reference'].get(name,0.) + 1.e-9
        check(abs(primary['quality'][name]['rmse']-reference['reference_rmse'][name])<=tolerance,
              'independent RMSE')
    print('Terrain, 6080 held-out cells, six gates passed in both runs. No speedup.')
    print('Packed RMSE %.6f, median %.2f M cells/s' %
          (primary['quality']['cuda_packed']['rmse'],
           primary['throughput']['cuda_packed']['cells_per_second']/1e6))
