"""Run inside B/. Only anonymous arrays enter algorithms. Input provenance in A/."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import numpy as np,csv,struct,sys,json,hashlib,time
from numpy.lib.stride_tricks import sliding_window_view as sw
from time import perf_counter as clock
W=400;K=2001;TAU=.95
edges=[(0,1),(2,3),(0,2),(0,3),(1,2),(1,3)]
tri=np.array([[0,2,4],[0,3,5],[1,2,3],[1,4,5]])
def contrast(a):return np.array([a[i]-a[j] for i,j in edges])
def rows(path):
    with open(path,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(path,z):
    if not z:return
    with Path(path).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,z[0].keys());w.writeheader();w.writerows(z)
