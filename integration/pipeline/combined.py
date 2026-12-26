"""Test all four final distributions together, installed from the exported bytes."""
import hashlib, tempfile, json, subprocess, sys, os, zipfile, argparse, shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def need(cond,why):
    if not cond:
        raise ValueError(why)

def expected(source):
    gpu=json.loads((source/'pipeline/results.json').read_bytes())
    consumer=json.loads((source/'projects/HIVE/evidence/local.json').read_bytes())
    pins={item['name']:item['sha256'] for item in gpu['wheels'].values()}
    pins[consumer['wheel']]=consumer['wheel_sha256']
    return gpu,consumer,pins

def check_record(data,source):
    gpu,hive,pins=expected(source)
    need(data['wheels']==pins and len(pins)==4,"package identities")
    need(len(data['reports'])==2,"expected ordinary and optimized")
    for row,reference in zip(data['reports'],hive['pipeline'],strict=True):
        need(row['gpu']==gpu['result'] and row['device']==gpu['result']['device'],"recorded GPU outputs")
        result=row['consumer']
        need(result.keys()==reference.keys(),"consumer completeness")
        for key in reference.keys()-{'sustained'}:
            need(result[key]==reference[key],"consumer mismatch in "+key)
        measured=result['sustained']
        need(measured['final']==reference['sustained']['final'] and measured['elapsed_ns']>0
             and measured['payload_mib_s']>0,"sustained transfer")

def verify(wheels,source,output):
    need(sys.platform=="win32" and not output.is_relative_to(source) and not output.exists(),
         "use Windows and a fresh output path outside the source")
    gpu,htest,pins=expected(source)
    with tempfile.TemporaryDirectory(prefix="rc26-") as temp:
        work=Path(temp)
        env=dict(os.environ, PIP_NO_INDEX='1', PIP_NO_CACHE_DIR='1', PYTHONDONTWRITEBYTECODE='1',
                 PIP_DISABLE_PIP_VERSION_CHECK='1', TRITON_CACHE_DIR=str(work/'triton'),
                 CUDA_CACHE_PATH=str(work/'cuda'), OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
        def execute(py, *args):
            p=subprocess.run([str(py),'-I','-B',*map(str,args)], cwd=work, env=env, capture_output=True, timeout=240)
            need(p.returncode==0,p.stderr[-1150:])
            return p.stdout
        py=sys.executable
        v=work/'env'
        execute(py,'-m','venv','--without-pip',v)
        target=v/'Scripts/python.exe'
        packages=sorted(wheels.glob('*.whl'))
        need(len(packages)==4,'expected four packages')
        digests={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in packages}
        need(digests==pins,'package differs from tested wheel')
        need((wheels/'SHA256SUMS').read_text() == ''.join(f"{digest}  {name}\n" for name,digest in digests.items()),"bad digest")
        execute(py,'-m','pip','--isolated','--disable-pip-version-check','--python',target,
                'install','--no-compile','--no-cache-dir','--no-index','--ignore-installed','--no-deps',*packages)
        site=v/'Lib/site-packages'
        paths=[p for p in sys.path if Path(p).name in ('site-packages','dist-packages')]
        (site/'local.pth').write_text(''.join(str(p)+'\n' for p in paths))
        # The packaged LatticeIR requires the pinned assembler under its own
        # interpreter prefix. Install the preexisting Triton package tree there.
        triton=Path(sys.executable).parent.parent/'Lib/site-packages/triton'
        shutil.copytree(triton,site/'triton',ignore=shutil.ignore_patterns('__pycache__'))
        for wheel in packages:
            with zipfile.ZipFile(wheel) as z:
                for name in z.namelist():
                    if '.dist-info/' not in name:
                        need(z.read(name)==(site/name).read_bytes(),"installed runtime differs")
        print("Shared offline install verified",flush=True)
        hive=source/'projects/HIVE'
        reports=[]
        for i,flags in enumerate(([],['-O'])):
            case=json.loads(execute(target,*flags,source/'pipeline/gpu_case.py',site).splitlines()[-1])
            need(case==gpu['result'],"combined GPU verification")
            consumer=json.loads(execute(target,*flags,hive/'tests/pipeline.py').splitlines()[-1])
            for key in ['mode','version','installed','last_epoch','retirement_damage','refused']:
                need(consumer[key]==htest['pipeline'][i][key],key)
            reports.append(dict(device=case['device'],gpu=case,consumer=consumer))
            print("PASS shared four-wheel test",consumer['mode'],flush=True)
        data=dict(wheels=digests,reports=reports)
        check_record(data,source)
        with output.open("x",encoding="utf8") as f:
            json.dump(data, f, indent=2)

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--wheels",type=Path)
    cli.add_argument("--out",type=Path)
    args=cli.parse_args()
    if bool(args.wheels)!=bool(args.out):
        cli.error("supply both --wheels and --out for a live test")
    check_record(json.loads((ROOT/'installed-four.json').read_bytes()),ROOT.parent)
    print('PASS. Joint installation evidence matches the four individual packages.')
    if args.wheels:
        verify(args.wheels.resolve(strict=True),ROOT.parent,args.out.resolve())
