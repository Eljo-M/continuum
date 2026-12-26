from pathlib import Path
import hashlib,sys,subprocess,json,runpy
ROOT=Path(__file__).resolve().parent
def verify():
    for name,digest in json.loads((ROOT/'INVENTORY.json').read_bytes()).items():
        if not (ROOT/name).resolve().is_relative_to(ROOT) or hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(name)
    if (ROOT/'projects').exists():
        for script in ('replay.py','combined.py'):
            subprocess.run([sys.executable,'-I','-B','-S',str(ROOT/'pipeline'/script)],cwd=ROOT,check=True,timeout=240)
    else:
        data=json.loads((ROOT/'pipeline/results.json').read_bytes())
        streams=runpy.run_path(str(ROOT/'pipeline/replay.py'))['scalar_streams']()
        rows=data['result']['routes']
        if len(rows)!=4 or any(tuple(row['sha256'])!=streams for row in rows):
            raise ValueError('projection differs')
        print('PASS. Four routes against the independent five-stream reference.')
if __name__=='__main__':verify()
