"""Offline, CPU-only. No real input signals or CUDA libraries are required."""
import csv,statistics,os
from pathlib import Path
os.environ['NUMBA_DISABLE_JIT']='1'
if not __debug__:raise RuntimeError('Enable assertions')
import run,prepare,extend,ultra
from run import gpu,policy,branch,np
if __name__=='__main__':
    assert len(extend.hashes)==1526 and len(extend.old)==271
    assert len(prepare.rows('sources.csv'))==len(prepare.rows('queries.csv'))==511
    gpu.init()
    z=np.ones(48)
    ids,g=gpu.shortest(z,3840)
    meta=np.column_stack((np.zeros(48),80*np.arange(48),np.full(48,3840))).astype('i4')
    plan=branch(policy(np.column_stack((ids,g)).astype('i4'),meta,z),meta,z)
    assert (plan[:,0]==ids).all() and (plan[:,1]&2047==g).all()
    path=Path(__file__).resolve().parent.parent/'tables'
    rows=prepare.rows(path/'resident-trials.csv')
    rows=[r for r in rows if r['batch']=='main7' and r['phase']=='timed']
    table=[r for r in prepare.rows(path/'resident.csv') if r['batch']=='main7' and r['phase']=='timed']
    assert len(rows)==16 and len(table)==4
    for row in table:
        sample=[r for r in rows if Path(r['lib']).stem==row['kernel'] and r['method']==row['method']]
        assert len(sample)==4 and all(r['digest']=='57415a999bb9f7e4eaaeef1d8c9ba064c8e7d276bfecb43e0339fae45966e809' for r in sample)
        for k in ('seconds','pre','post','packets','hits'):
            assert statistics.median(float(r[k]) for r in sample)==float(row[k])
        print(row['kernel'],row['method'],row['seconds'],row['hits'])
    print('CPU verifier, planner and archived medians passed.')

