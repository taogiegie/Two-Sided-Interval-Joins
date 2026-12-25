"""CPU checkpoint and fixed-slab matching on the stored six-edge records.
Do not compare times here with timings on other machines.
"""
import os
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS']:
    os.environ[key]='1'
import argparse,hashlib,json,math,platform,statistics,sys,time
from fractions import Fraction
from pathlib import Path
import numba
import numpy as np
from numba import njit
import verify400 as v
W,K=400,2001
TRI=v.TRI
T=.95
GAP=1.e-12
BS=256
# bound for ordered-coordinate pretest. Ambiguous windows are retained.
@njit(cache=True)
def moments(z):
    m,l=z.shape[0],z.shape[2]-W+1
    out=np.zeros((m,2,l,2),np.float64)
    for f in range(m):
        for h in range(2):
            for b in range(0,l,256):
                origin=z[f,h,b];u=s=ss=0.
                for j in range(b,min(b+256,l)+W-1):
                    a=z[f,h,j]-origin
                    u=max(u,abs(a))
                    s+=a;ss+=a*a
                    if j>=b+W:
                        d=z[f,h,j-W]-origin
                        s-=d;ss-=d*d
                    if j>=b+W-1:
                        i=j-W+1
                        e=ss-s*s/W
                        avg=origin+s/W
                        out[f,h,i,0]=avg
                        if e>max(1.e-14,1.e-6*u*u,1.e-18*avg*avg) and math.isfinite(e):
                            out[f,h,i,1]=1/math.sqrt(e)
    return out
def phase(x,y,r,s):
    # Orthogonal half-window projection of centered, unit-normalized signals.
    # Aggregate both query and source histograms over all active alignments.
    width=math.sqrt(2*(1-T))
    def hists(a,b):
        c=np.cumsum(a[:,:2,:],2)
        c=np.concatenate([np.zeros((*c.shape[:2],1)),c],axis=2)
        half=W//2
        h=(2*c[:,:,half:-half]-c[:,:,W:]-c[:,:,:-W])*b[:,:,:,1]/math.sqrt(W)
        labels=np.clip(np.floor((h+1.)/width),0,6).astype('i1')
        return np.stack([(labels==j).sum(0) for j in range(7)],axis=-1)
    N,n=r.shape[2],s.shape[2]
    p=np.concatenate([np.zeros((2,1,7)),np.cumsum(hists(x,r),axis=1)],axis=1)
    t=np.arange(n);a=np.maximum(0,t-n+K);b=np.minimum(N,N-K+t+1)
    cnt=p[:,b]-p[:,a]+hists(y,s)*(b-a)[None,:,None]
    w=cnt.max(axis=-1).sum(axis=0)/((len(x)+len(y))*(b-a))
    score=np.bincount(t%K,weights=w,minlength=K)
    return int(score.argmin())

@njit(cache=True)
def test(x,y,r,s,f,i,h,t,d):
    u=t+d
    mx,rx=r[f,h,u,0],r[f,h,u,1]
    my,ry=s[i,h,t,0],s[i,h,t,1]
    if rx==0 or ry==0:return True
    acc=0.
    j=0
    for b in range(0,W,8):
        for w in range(8):
            a=(x[f,h,u+j]-mx)*rx-(y[i,h,t+j]-my)*ry
            acc+=a*a
            j+=37
            if j>=W:j-=W
        if acc>.106:return False
    return True

@njit(cache=True)
def strip(x,y,r,s,f,i,h,d,t,p,q):
    # Only after the aligned checkpoint has passed on edge h.
    work=0
    if q!=t:
        work+=1
        if not test(x,y,r,s,f,i,h,q,d):return False,work
    if p+K-1!=t and p+K-1!=q:
        work+=1
        if not test(x,y,r,s,f,i,h,p+K-1,d):return False,work
    lo=p;hi=q
    for j in (4,2,6,1,3,5,7):
        u=q-j*K//8
        if lo<=u:
            work+=1
            if not test(x,y,r,s,f,i,h,u,d):
                lo=u+1
                if lo>hi:return False,work
        if hi>u:
            work+=1
            if not test(x,y,r,s,f,i,h,u+K,d):
                hi=u
                if lo>hi:return False,work
    return True,work

@njit(cache=True)
def active(x,y,r,s,shift,apply_strip):
    # List each source/query/lag key once after the same six-edge checkpoint screen.
    N,n=r.shape[2],s.shape[2]
    jobs=[]
    first=survivors=extra=probes=refined=0
    for i in range(len(y)):
        for f in range(len(x)):
            for d in range(K-n,N-K+1):
                a=max(0,-d);b=min(n-K,N-K-d)
                for t in range(a+(shift-a)%K,b+K,K):
                    p=max(a,t-K+1);q=min(b,t)
                    good=False
                    for h in range(2):
                        probes+=1
                        if not test(x,y,r,s,f,i,h,t,d):continue
                        first+=1
                        if apply_strip:
                            survives,w=strip(x,y,r,s,f,i,h,d,t,p,q)
                            extra+=w
                            if not survives:continue
                        survivors+=1
                        good=True
                    if good:
                        refined+=1
                        if v.broad(x[f],y[i],t+d,t,T):
                            jobs.append((i,f,d))
                            break
    return jobs,(probes,first,extra,survivors,refined)

# Implementation of VerifyPair2Way with lazy rolling bounds, reusing touched
# tiles across triples. A candidate is the pair of windows on a fixed triple.
@njit(cache=True)
def point(x,y,u,t,h,z,done,pos,stats):
    stats[0]+=1
    b=pos//BS
    if not done[h,b]:
        a=b*BS
        end=min(a+BS,z.shape[1])
        v.enclosed(x[h],y[h],u+a,t+a,z[h,a:end])
        done[h,b]=True
        stats[1]+=end-a
    if z[h,pos,1]<T-GAP:return False
    if z[h,pos,0]>T+GAP:return True
    stats[2]+=1
    return True

@njit(cache=True)
def passed(x,y,u,t,h,z,done,pos,stats):
    for e in TRI[h]:
        if not point(x,y,u,t,e,z,done,pos,stats):return False
    return True

@njit(cache=True)
def runs(x,y,d,shift,direct):
    t=max(0,-d);u=t+d
    n=min(x.shape[-1]-u,y.shape[-1]-t)-W+1
    z=np.empty((6,n,2))
    done=np.zeros((6,(n+BS-1)//BS),np.bool_)
    stats=np.zeros(8,np.int64)
    ok=[]
    if direct:
        for h in range(4):
            skip=0
            for cur in range((shift-t)%K,n,K):
                if cur<skip or not passed(x,y,u,t,h,z,done,cur,stats):continue
                stats[3]+=1
                # Algorithm 2, lines 6-9
                a=cur
                while a>0 and passed(x,y,u,t,h,z,done,a-1,stats):
                    a-=1;stats[4]+=1
                # jump to a+K-1, then traverse backwards (lines 10-14)
                tc=a+K-1
                if tc>=n:continue
                q=tc
                while q>cur and passed(x,y,u,t,h,z,done,q,stats):
                    q-=1;stats[5]+=1
                if q>cur:
                    stats[6]+=1
                    continue
                # Finish maximal support (lines 15-19).
                b=max(tc,cur)+1
                while b<n and passed(x,y,u,t,h,z,done,b,stats):
                    b+=1;stats[7]+=1
                skip=b
                ok.append((h,a,b))
    else:
        for h in range(6):
            v.enclosed(x[h],y[h],u,t,z[h])
        stats[1]=6*n
        for h in range(4):
            a=0
            for e in range(n):
                good=True
                for g in TRI[h]:
                    stats[0]+=1
                    if z[g,e,1]<T-GAP:
                        good=False
                        break
                    if z[g,e,0]<=T+GAP:stats[2]+=1
                if not good:
                    if e-a>=K:ok.append((h,a,e))
                    a=e+1
            if n-a>=K:ok.append((h,a,n))
    return ok,z,stats

def finish(x,y,jobs,shift,direct):
    # Any undecided Boolean triggers the exact integer diagonal fallback.
    # The same rigorous upper/lower-bound minimum refinement is used for all arms.
    out=[];stat=np.zeros(10,'int64')
    for i,f,d in jobs:
        ok,z,k=runs(x[f],y[i],d,shift,direct)
        stat[:8]+=k
        if k[2]:
            stat[8]+=1
            for l,h,a,b,p,q in v.diagonal(v.Exact(x[f]),v.Exact(y[i]),d):
                out.append((i,f,l,h,a,b,str(Fraction(p,q))))
            continue
        u=max(0,d);t=max(0,-d)
        exact={}
        for h,a,b in ok:
            up=min(z[e,a:b,1].min() for e in TRI[h])
            lo=hi=1
            for e in TRI[h]:
                for k0 in np.flatnonzero(z[e,a:b,0]<=up):
                    w=int(k0)+a
                    if (e,w) not in exact:
                        exact[e,w]=v.precise_one(x[f,e],y[i,e],u+w,t+w)
                        stat[9]+=1
                    p,q=exact[e,w]
                    if p*hi<q*lo:lo,hi=p,q
            out.append((i,f,d,h,t+a,t+b+W-1,str(Fraction(lo,hi))))
    return sorted(out),stat.tolist()

def run(x,y,method):
    tick=time.perf_counter
    start=tick()
    r,s=moments(x),moments(y)
    a=tick()
    shift=phase(x,y,r,s) if '-D' in method else K-1
    b=tick()
    jobs,c=active(x,y,r,s,shift,method.startswith('Strip'))
    e=tick()
    out,st=finish(x,y,jobs,shift,method.startswith('CP'))
    end=tick()
    fields=dict(zip(['probes','edge_hits','extra','survivors','broad_checks'],c))
    fields.update(zip(['triple_edge_checks','computed_bounds','uncertain','left_attempts','left_steps','jump_back_steps','jump_rejections','right_steps','fallback','minimum_refinements'],st))
    fields.update(method=method,phase=shift,nlags=len(jobs),hits=len(out),build=a-start,plan=b-a,scan=e-b,verify=end-e,total=end-start)
    return out,fields

