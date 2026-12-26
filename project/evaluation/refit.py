"""Independently reconstruct the DEM regression with the Python standard library only."""
from ast import literal_eval
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from struct import pack, unpack, unpack_from
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from protocol import check, load_plan, pinned


def observations(source, plan):
    payload = source.read_bytes()
    pinned(payload,plan['source']['sha256'])
    with ZipFile(BytesIO(payload)) as archive:
        raw = archive.read('elevation.npy')
    check(raw[:8]==b'\x93NUMPY\x01\x00','NumPy v1 header')
    end = 10 + unpack_from('<H',raw,8)[0]
    check(literal_eval(raw[10:end].decode('ascii'))==
          {'shape':(344,403),'descr':'<i2','fortran_order':False}, 'elevation array')
    grid = unpack('<138632h',raw[end:])
    train,test = [],[]
    # Traverse source coordinates without constructing a NumPy tile view.
    for top in range(0,342,9):
        for left in range(0,396,9):
            if left==297:
                continue
            inputs = [grid[403*(top+r)+left+c] for r in range(0,9,2) for c in range(0,9,2)]
            target = [grid[403*(top+r)+left+c] for r in range(1,9,2) for c in range(1,9,2)]
            corner_sums = [sum(inputs[j+k] for k in (0,1,5,6))
                           for j in range(20) if j%5<4]
            (train if left<297 else test).append((inputs,corner_sums,target))
    check((len(train),len(test))==(1254,380), 'split')
    return train,test


def f32(x):
    return unpack('<f',pack('<f',x))[0]


def dot(x,y):
    return math.fsum(a*b for a,b in zip(x,y))


def solve(train):
    # Accumulate exact integer sufficient statistics. Remove the factors from
    # centering by 25 and dividing surrounding sums by 4 after accumulation.
    design = []
    targets = []
    for values,corners,y in train:
        total = sum(values)
        design.append([25*x-total for x in values])
        targets.append([4*v-c for v,c in zip(y,corners)])
    columns = list(zip(*design))
    gram = [[sum(a*b for a,b in zip(u,v))/625 for u in columns] for v in columns]
    penalty = math.fsum(gram[i][i] for i in range(25))/1250
    lower = [[0.0]*25 for _ in range(25)]
    for i in range(25):
        for j in range(i+1):
            s = gram[i][j]-dot(lower[i][:j],lower[j][:j])
            lower[i][j] = math.sqrt(s+penalty) if i==j else s/lower[j][j]
    weights = []
    for target in zip(*targets):
        rhs = [sum(a*b for a,b in zip(col,target))/100 for col in columns]
        z = []
        for i in range(25):
            z.append((rhs[i]-dot(lower[i],z))/lower[i][i])
        x = [0.0]*25
        for i in range(24,-1,-1):
            x[i] = (z[i]-math.fsum(lower[k][i]*x[k] for k in range(i+1,25)))/lower[i][i]
        weights.extend(map(f32,x))
    return weights,penalty


def quantize(weights):
    # Only the ordinary finite-scale regime of the pinned task is needed.
    scale = f32(max(map(abs,weights))/2688)
    fp8 = [b/512 if b<8 else (8+b%8)*2.**(b//8-10) for b in range(127)]
    fp4 = [0.,0.5,1.,1.5,2.,3.,4.,6.]
    nibbles,blocks,decoded = [],[],[]
    def nearest(value,table):
        return min(range(len(table)), key=lambda i:(abs(value-table[i]),i%2))
    for start in range(0,400,16):
        block = weights[start:start+16]
        code = nearest(f32(max(map(abs,block))/f32(6*scale)),fp8)
        blocks.append(code)
        factor = f32(scale*fp8[code])
        inverse = f32(1/factor) if factor else 0.
        for value in block:
            i = nearest(abs(f32(value*inverse)),fp4)
            negative = math.copysign(1.,value)<0
            nibbles.append(i+8*negative)
            decoded.append(math.copysign(f32(fp4[i]*factor),value))
    wire = bytes(a+16*b for a,b in zip(nibbles[::2],nibbles[1::2]))+bytes(blocks)+pack('<f',scale)
    return wire,decoded


def digest(fmt,values):
    return sha256(pack('<'+str(len(values))+fmt,*values)).hexdigest()


def audit(dataset, report):
    plan = load_plan()
    train,test = observations(dataset,plan)
    weights,penalty = solve(train)
    check(math.isclose(penalty,report['fit_lambda'],rel_tol=1e-12), 'ridge strength')
    check(digest('f',weights)==report['weight_sha256'], 'independent fit')
    check(digest('h',[v for x,_,_ in test for v in x])==report['anchor_sha256'], 'test features')
    check(digest('h',[v for _,_,y in test for v in y])==report['target_sha256'], 'test labels')
    wire,decoded = quantize(weights)
    check(sha256(wire).hexdigest()==report['encoding']['sha256'], 'packed wire bytes')
    check(digest('f',decoded)==report['encoding']['decoded_sha256'], 'decoded weights')
    results = {}
    for route,w in [('four_corner',[0.]*400),('cpu_fp32',weights),
                    ('cuda_fp32',weights),('cuda_packed',decoded)]:
        tolerance = report['max_abs_vs_reference'].get(route,0.)+1.e-9
        errors = []
        for inputs,corners,target in test:
            centered = [v-sum(inputs)/25 for v in inputs]
            for j in range(16):
                estimated = corners[j]/4 + dot(centered,w[25*j:25*j+25])
                errors.append(abs(estimated-target[j]))
        rmse = math.sqrt(dot(errors,errors)/len(errors))
        recorded = report['summary']['quality'][route]
        check(abs(rmse-recorded['rmse'])<=tolerance,'task RMSE')
        check(abs(math.fsum(errors)/len(errors)-recorded['mae'])<=tolerance, 'task MAE')
        for (start,stop),stats in zip(plan['split']['test_bands_rows'],report['bands'][route]):
            band = errors[start*160:stop*160]
            check(abs(math.sqrt(dot(band,band)/len(band))-math.sqrt(stats['sse']/len(band)))<=tolerance
                  and abs(math.fsum(band)-stats['sae'])<=tolerance*len(band)
                  and abs(max(band)-stats['max_abs'])<=tolerance, 'regional summary')
            check(sum(v<=5-tolerance for v in band)<=stats['within5']<=sum(v<=5+tolerance for v in band),
                  'regional hit count')
        results[route] = rmse
    return dict(training_patches=len(train),test_patches=len(test),
                weight_count=len(weights),wire_bytes=len(wire),reference_rmse=results,
                matching_weights=True,matching_wire=True,matching_regions=20)


if __name__=='__main__':
    if len(sys.argv)!=2:
        raise SystemExit('Supply the local path to the pinned Matplotlib jacksboro_fault_dem.npz')
    report = json.loads((HERE.parent/'evidence/terrain.json').read_text(encoding='utf8'))
    print(json.dumps(audit(Path(sys.argv[1]), report),sort_keys=True,indent=2))
