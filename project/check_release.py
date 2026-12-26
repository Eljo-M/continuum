"""Read-only evidence checks with the standard library. No package installation."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import tomllib


ROOT = Path(__file__).resolve().parent
HEX = re.compile(r'[0-9a-f]{64}')
NAME = 'continuum-nvfp4'
ORIGIN = '27bed80c7ae3432fc10eaf8c4a0cc26a327812815a2beca54964c4dee4057a2f'


def check(condition, message):
    if not condition:
        raise SystemExit('FAIL ' + message)


def unique(pairs):
    record = dict(pairs)
    check(len(record) == len(pairs), 'duplicate JSON field')
    return record


def read(relative):
    return json.loads((ROOT / relative).read_text(encoding='utf8'), object_pairs_hook=unique)


def verify_source():
    inventory = {}
    for p in ROOT.rglob('*'):
        name = p.relative_to(ROOT).as_posix()
        check(not p.is_symlink() and not getattr(p, 'is_junction', lambda: False)(), name)
        if p.is_dir() or name == 'hashes.json':
            continue
        check(p.is_file() and (p.suffix in {'.py','.md','.json','.toml'} or name == 'LICENSE'),
              'unexpected file ' + name)
        data = p.read_bytes()
        check(b'\0' not in data, 'binary data in ' + name)
        text = data.decode('utf8')
        if p.suffix == '.py':
            compile(text, name, 'exec', dont_inherit=True)
        inventory[name] = sha256(data).hexdigest()
    check(inventory == read('hashes.json'), 'source manifest or file inventory changed')
    origin = read('origin.json')
    check(origin['sha256'] == ORIGIN and all(HEX.fullmatch(h) for h in origin['source_files'].values()),
          'upstream provenance')
    project = tomllib.loads((ROOT/'pyproject.toml').read_text(encoding='utf8'))['project']
    check(project['name'] == NAME and project['version'] == '0.24.0rc1', 'distribution metadata')
    return project


def evidence(file, project, extra=()):
    report = read('evidence/' + file + '.json')
    check(report['name']==NAME and report['version']==project['version'] and
          report['dependencies']==project['dependencies']+list(extra) and
          report['wheel']==NAME.replace('-','_')+'-'+project['version']+'-py3-none-any.whl'
          and HEX.fullmatch(report['wheel_sha256']), file+' build record')
    normal, optimized = report['runs']
    check(normal['installed'] is True and normal['version']==project['version'] and
          normal['mode']=='normal' and optimized == (normal | {'mode':'optimized'}),
          file+' installed runtime modes')
    return report['wheel_sha256'], normal


def main():
    project = verify_source()
    wheel, cpu = evidence('cpu', project)
    gpu_wheel, gpu = evidence('cuda', project, project['optional-dependencies']['cuda'])
    check(wheel == gpu_wheel, 'CPU and CUDA builds differ')
    rows, worker = cpu['rows'], cpu['report']
    check(len(rows)==21 and worker['checks']==22 and worker['maxima']==[1]*4 and
          worker['routes']==['dense_fp32','dense_fp64_tiny'] and
          worker['profile']=='windows-x64-cpython312-torch211-cu128-mkl-cpu1' and
          worker['torch']==gpu['torch']=='2.11.0+cu128' and HEX.fullmatch(worker['request'])
          and HEX.fullmatch(worker['result']), 'CPU worker report')
    observed = dict(exact=0, tiny=0, bounded=0)
    for row in rows:
        count = row['m'] * row['n']
        check(count==row['elements'] and count>0 and HEX.fullmatch(row['sha256']), 'product record')
        if row['kind']=='fp64_reference':
            observed['bounded'] += count
            check(0 <= row['max_bound_ratio'] <= 1, 'CPU error bound')
        else:
            observed['exact'] += count
            if row['kind'].startswith('tiny_'):
                observed['tiny'] += count
    check(observed == cpu['counts'] == dict(exact=49320, tiny=144, bounded=2127),
          'CPU counts')
    check(cpu['caller_settings_unchanged'] is True and cpu['caller_flushing'] is True and
          cpu['tensor_output_independent'] is True and cpu['scalar_roundtrip_lost_subnormal'] is True
          and cpu['tensor_rejections']==6 and cpu['tensor_snapshots']==2 and cpu['wire_rejections']==3
          and cpu['mixed_invalid_batch']=={'exit':2, 'returned_bytes':0}, 'tensor and worker guards')
    check(gpu['backend']=='triton' and 'RTX 5060' in gpu['gpu'] and
          gpu['packed_oracle_equal'] is True and 0 <= gpu['max_bound_ratio'] <= 1 and
          gpu['counts']==dict(exact=12285,bounded=1365,empty=3,graph_replays=3), 'CUDA evidence')
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT/'evaluation'))
    from review import review
    review(read, wheel)
    sys.path.insert(0, str(ROOT/'scaling'))
    from audit26 import review as scaling_review
    scaling_review(read, wheel)
    print('PASS', NAME, 'source and recorded installed tests in both modes')
    print('CPU', cpu['counts'], 'CUDA', gpu['counts'])


if __name__ == '__main__':
    main()
