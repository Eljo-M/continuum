"""Offline task replay. Build the frozen candidate, install into a fresh environment and measure."""
import argparse
from hashlib import sha256
from importlib.metadata import distribution, version
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def require(condition, label):
    if not condition:
        raise RuntimeError(label)


def replay(folder, fit, probe):
    expected = json.loads((ROOT/'evidence/cuda.json').read_text(encoding='utf8'))
    for spec in expected['dependencies']+['matplotlib==3.11.2']:
        package, pin = spec.split('==')
        require(version(package)==pin, 'requires locally installed ' + spec)
    for name, pin in expected['build'].items():
        require(version(name) == pin, 'expected build tool ' + name + '==' + pin)
    source = folder/'package'
    shutil.copytree(ROOT/'src', source/'src', ignore=shutil.ignore_patterns('__pycache__'))
    for name in ('README.md','pyproject.toml'):
        shutil.copyfile(ROOT/name,source/name)
    cc = distribution('triton-windows').locate_file('triton/runtime/tcc/tcc.exe')
    require(cc.is_file(), 'missing Triton bundled compiler')
    env = dict(os.environ, CC=str(cc), TEMP=str(folder), TMP=str(folder),
               TRITON_CACHE_DIR=str(folder/'cache'), SOURCE_DATE_EPOCH='1704067200',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               NUMEXPR_NUM_THREADS='1', CUDA_MODULE_LOADING='EAGER')
    def run(command, *, output=False):
        return subprocess.run(command, cwd=folder, env=env, timeout=540, check=True,
                              stdout=subprocess.PIPE if output else None)
    caller = [sys.executable, '-I', '-B']
    pip = caller + ['-m','pip','--isolated','--disable-pip-version-check']
    run(pip+['wheel','--no-index','--no-cache-dir','--no-deps','--no-build-isolation',
             '--wheel-dir',str(folder),str(source)])
    wheel = folder/expected['wheel']
    wheel_hash = sha256(wheel.read_bytes()).hexdigest()
    require(wheel_hash == expected['wheel_sha256'], 'unexpected wheel bytes')
    prefix = folder/'venv'
    run(caller+['-m','venv','--without-pip',str(prefix)])
    exe = str(prefix/'Scripts/python.exe')
    sites = [str(Path(x).resolve()) for x in sys.path if Path(x).name=='site-packages']
    (prefix/'Lib/site-packages/approved.pth').write_text('\n'.join(sites)+'\n',encoding='utf8')
    run(pip+['--python',exe,'install','--no-index','--no-cache-dir','--no-deps',
             '--ignore-installed','--no-compile',str(wheel)])
    command = [exe,'-I','-B',*(['-O'] if sys.flags.optimize else []),str(HERE/'measure.py'), str(fit)]
    if probe:
        command.append('--probe')
    result = json.loads(run(command,output=True).stdout)
    result['wheel_sha256'] = wheel_hash
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit',required=True,type=Path,help='CPU fit directory')
    parser.add_argument('--probe',action='store_true',help='compiler readiness only')
    parser.add_argument('--scratch',required=True,type=Path,help='existing external build directory')
    parser.add_argument('--report',required=True,type=Path,help='new external JSON result')
    args = parser.parse_args()
    if not sys.flags.isolated or not sys.flags.dont_write_bytecode:
        parser.error('run with python -I -B')
    if any(p.resolve().is_relative_to(ROOT) for p in (args.scratch,args.report)) or args.report.exists():
        parser.error('use an external scratch directory and unused report path')
    with tempfile.TemporaryDirectory(prefix='scale-',dir=args.scratch.resolve()) as work:
        report = replay(Path(work), args.fit.resolve(), args.probe)
    with args.report.open('x',encoding='utf8',newline='\n') as f:
        print(json.dumps(report,sort_keys=True,allow_nan=False),file=f)
    print(json.dumps(report['summary'],indent=2,sort_keys=True,allow_nan=False))


if __name__ == '__main__':
    main()
