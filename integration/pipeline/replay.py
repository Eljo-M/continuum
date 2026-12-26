"""Rebuild, install into a temporary directory, and run the three-wheel GPU example."""
from hashlib import sha256
from pathlib import Path
import argparse
import os
import json
import itertools
import subprocess
import sys
import shutil
import tempfile
import zipfile
from struct import pack

HERE = Path(__file__).resolve().parent
MODULES = {"Kestrel":"kestrel_batch","LatticeIR":"latticeir_fixed","CONTINUUM":"continuum_nvfp4"}


def need(ok,msg):
    if not ok:
        raise ValueError(msg)


def digest(data):
    return sha256(data).hexdigest()


def source(root, name):
    path = root/name
    return path if path.exists() else root/name.lower()


def members(path):
    return {f.relative_to(path).as_posix():digest(f.read_bytes()) for f in sorted(path.rglob("*"))
            if f.is_file() and "__pycache__" not in f.parts}


def inventory(root):
    return {k:members(source(root,k)/"src") for k in MODULES}


def scalar_streams():
    # Use only Python integers, with a separate indexing and reduction path.
    signs={"-":-1,"0":0,"+":1}
    matrix=(HERE/"coefficients.txt").read_text(encoding="ascii").splitlines()
    need(len(matrix)==33 and all(len(r)==512 for r in matrix),"weight shape")
    weights=[[signs[c] for c in r] for r in matrix]
    h1,h2,h3,h4,h5=(sha256() for _ in range(5))
    offsets=[(5*j)%11-5 for j in range(512)]
    # Independent projection oracle uses linearity, not a second GPU-style dot.
    adjustment=[sum(v*w for v,w in zip(offsets,r,strict=True)) for r in weights]
    for i in range(1024):
        state=[(i*13+j*7)%65-32 for j in range(512)]
        for j in range(1,512,4):
            state[j]=(3*i+11*j+5*15)%69-34
        twice=[3*x+2*(j%19-9) for j,x in enumerate(state)]
        y=[sum(v*w for v,w in zip(twice,r))/2 for r in weights]
        h1.update(pack("<512f",*state))
        h2.update(pack("<512f",*(v/2 for v in twice)))
        h3.update(pack("<33f",*y))
        h4.update(pack("<512f",*(v/2+z for v,z in zip(twice,offsets,strict=True))))
        h5.update(pack("<33f",*(v+z for v,z in zip(y,adjustment,strict=True))))
    return tuple(h.hexdigest() for h in (h1,h2,h3,h4,h5))


def validate(root, record):
    need(record["sources"]==inventory(root) and record["script"]==digest((HERE/"gpu_case.py").read_bytes()),
         "source change")
    need(record["modes"]==["normal","optimized"] and set(record["wheels"])==set(MODULES),"build profiles")
    for name, row in record["wheels"].items():
        need(row["name"].startswith(MODULES[name]+"-") and len(bytes.fromhex(row["sha256"]))==32,"wheel")
        evidence={"Kestrel":"portable-win.json","LatticeIR":"installed-rc4.json","CONTINUUM":"terrain.json"}
        product=json.loads((source(root,name)/"evidence"/evidence[name]).read_bytes())
        need(row["sha256"]==product["wheel_sha256"],"integration wheel differs from standalone "+name)
        if "wheel" in product:
            need(row["name"]==product["wheel"],"integration wheel name differs from standalone "+name)
    result=record["result"]
    need(result["shape"]==[1024,512,33] and result["frames"]==16 and result["selection"]==128,
         "case geometry")
    need(result["inputs_refused"]==20 and result["backend"]=="triton","controls")
    need(result["post_write_values"]==4*1024*512 and result["row_values"]==8*1024*512 and
         result["final_values"]==8*1024*33,"coverage")
    routes=result["routes"]
    need([(r["compact"],r["method"]) for r in routes]==
         list(itertools.product([False,True],["update_many","update_latest"])),"missing route")
    streams, = {tuple(r["sha256"]) for r in routes}
    need(len(set(streams))==5 and all(len(bytes.fromhex(s))==32 for s in streams),"output record")
    need(streams==scalar_streams(),"independent scalar mismatch")


def run(root):
    with tempfile.TemporaryDirectory(prefix="pipeline-") as td:
        staging=Path(td)
        env=dict(os.environ, SOURCE_DATE_EPOCH="1798243200", PIP_NO_INDEX="1", PIP_DISABLE_PIP_VERSION_CHECK="1",
                 PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                 TRITON_CACHE_DIR=str(staging/"triton"), CUDA_CACHE_PATH=str(staging/"cuda"))
        def invoke(args, cwd=staging):
            p=subprocess.run([sys.executable,"-I","-B",*args],cwd=cwd,env=env,capture_output=True,timeout=300)
            need(p.returncode==0,(p.stdout+p.stderr).decode(errors="replace")[-2200:])
            return p.stdout
        install=staging/"site"
        wheels=staging/"wheels"
        expected=inventory(root)
        built={}
        pip=["-m","pip","--isolated","--disable-pip-version-check"]
        offline=["--no-index","--no-deps","--no-cache-dir"]
        for project, package in MODULES.items():
            env["SOURCE_DATE_EPOCH"]="1704067200" if project=="CONTINUUM" else "1798243200"
            copy=staging/project
            shutil.copytree(source(root, project),copy,ignore=shutil.ignore_patterns(
                ".git","__pycache__","build","dist","*.egg-info",".venv"))
            invoke(pip+["wheel",*offline,"--no-build-isolation","--wheel-dir",str(wheels),"."],copy)
            wheel, = wheels.glob(package+"-*.whl")
            if project=="Kestrel":
                import runpy
                portable=runpy.run_path(str(copy/"portable.py"))["build"]
                wheel.write_bytes(portable(wheel.read_bytes()))
            with zipfile.ZipFile(wheel) as z:
                files={k:digest(z.read(k)) for k in z.namelist() if k.startswith(package+"/")}
                need(files==expected[project],"wheel members "+project)
            built[project]=dict(name=wheel.name,sha256=digest(wheel.read_bytes()))
        invoke(pip+["install",*offline,"--no-compile","--target",str(install),*map(str,sorted(wheels.glob("*.whl")))])
        for project,files in expected.items():
            need(all(digest((install/k).read_bytes())==v for k,v in files.items()),"install mismatch "+project)
        outcomes=[json.loads(invoke([*flags,str(HERE/"gpu_case.py"),str(install)]).splitlines()[-1])
                  for flags in ([],["-O"])]
        need(outcomes[0]==outcomes[1],"optimized run changed outputs")
        record=dict(sources=expected,script=digest((HERE/"gpu_case.py").read_bytes()),
                    modes=["normal","optimized"],wheels=built,result=outcomes[0])
        validate(root,record)
        return record


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projects",type=Path,default=HERE.parent/"projects")
    parser.add_argument("--cuda",action="store_true")
    parser.add_argument("--out",type=Path)
    opts=parser.parse_args()
    projects=opts.projects.resolve()
    if opts.cuda:
        if opts.out:
            need(not opts.out.exists() and not opts.out.resolve().is_relative_to(HERE) and
                 not any(opts.out.resolve().is_relative_to(source(projects,k)) for k in MODULES),
                 "output must be new and outside source trees")
        observed=run(projects)
        if opts.out:
            with opts.out.open("x",encoding="utf8",newline="\n") as file:
                file.write(json.dumps(observed,indent=2)+"\n")
        else:
            known=json.loads((HERE/"results.json").read_bytes())
            validate(projects,known)
            need(observed["result"]["routes"]==known["result"]["routes"],"different output values")
    else:
        need(not opts.out,"--out requires --cuda")
        validate(projects,json.loads((HERE/"results.json").read_bytes()))
    print("PASS. Four routes, two projections and twenty rejection controls per mode.",
          "Live replay." if opts.cuda else "Recorded evidence.")
