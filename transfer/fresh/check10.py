"""Reparse prices and times using the CSV reader and check every stored view."""
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal, localcontext
from datetime import datetime, timezone
from hashlib import sha256
import csv
import io
from itertools import combinations
from pathlib import Path
import json
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parent
ASSETS = 'XLM ETC FIL AAVE SUI INJ OP ARB'.split()
START = int(datetime(2024,10,1,tzinfo=timezone.utc).timestamp())*1000
END = int(datetime(2025,1,1,tzinfo=timezone.utc).timestamp())*1000


def stamp(t):
    return datetime.fromtimestamp((START + 60000*t+59999)/1000, timezone.utc).isoformat(timespec='milliseconds').replace('+00:00','Z')


def prices(pair):
    market, asset = pair
    vals = []
    lut = {}
    manifest = json.loads((ROOT/'sources10.json').read_bytes())
    with localcontext() as ctx:
        ctx.prec = 38
        for month in (10,11,12):
            path = ROOT/f'{market}-{asset}-2024-{month}.zip'
            assert sha256(path.read_bytes()).hexdigest() == manifest[path.name]['sha256']
            with zipfile.ZipFile(path) as archived, archived.open(archived.namelist()[0]) as stream:
                rows = csv.reader(io.TextIOWrapper(stream, encoding='ascii'))
                if market == 'um':
                    next(rows)
                for r in rows:
                    assert int(r[0]) == START+60000*len(vals) == int(r[6])-59999
                    if r[4] not in lut:
                        lut[r[4]] = float(Decimal(r[4]).ln())
                    vals.append(lut[r[4]])
    assert len(vals)*60000 == END-START
    return np.asarray(vals)


def main():
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    with ProcessPoolExecutor(6) as pool:
        data = np.stack(list(pool.map(prices, [(p,a) for p in ('spot','um') for a in ASSETS]))).reshape(2,8,-1)
    with (ROOT/'autumn.csv').open() as f:
        rows = list(csv.DictReader(f))
    with (ROOT/'arrivals.csv').open() as f:
        times = list(csv.DictReader(f))
    with np.load(ROOT/'autumn.npz') as z:
        x,y,lag,ids = (z[k] for k in ('X','Y','lag','id'))
    assert len(rows)==len(x)==len(y)==len(ids)==len(lag)==420 and len(times)==30
    gs = [g for g in combinations(range(8),4) if g[0]^g[1]==g[2]^g[3]]
    assert len(gs)==14
    for i,r in enumerate(rows):
        b,g = divmod(i,14)
        s = b*4396
        assert int(r['source'])==int(r['query'])==ids[i]==i
        assert int(r['batch'])==b==int(times[b]['batch']) and int(r['group'])==g
        assert r['fields'].split()==[ASSETS[k] for k in gs[g]]
        assert lag[i]==int(r['lag'])==300*(-1)**(b+g)
        assert r['batch_ready_utc']==times[b]['batch_ready_utc']==stamp(s+4395)
        assert int(times[b]['query_begin'])==14*b and int(times[b]['query_end'])==14*(b+1)
        assert int(times[b]['batch_ready_ms'])==int(r['batch_ready_ms'])==START+(s+4396)*60000-1
        for side,(arr,key) in enumerate(((x,'x'),(y,'y'))):
            start = s+max(int(lag[i])*(2*side-1),0)
            assert r[key+'_first_close_utc']==stamp(start)
            assert r[key+'_last_close_utc']==stamp(start+4095)
            assert r[key.upper()+'_sha256']==sha256(arr[i].tobytes()).hexdigest()
            A,B,C,D = data[side,list(gs[g]),start:start+4096]
            assert np.array_equal(np.array([A-B,C-D,A-C,A-D,B-C,B-D]),arr[i])
    print('All 48 source files, 30 batches and 420 pairs match.')
    flat={}
    for name,arr in [('X',x),('Y',y)]:
        counts = np.pad(np.cumsum(arr[...,1:]!=arr[...,:-1], axis=-1,dtype='i4'), ((0,0),(0,0),(1,0)))
        flat[name] = {w:int((counts[...,w-1:]==counts[...,:1-w]).sum()) for w in (128,256,400,800)}
    print('Constant edge windows', flat)


if __name__=='__main__':
    main()
