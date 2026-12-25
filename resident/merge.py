from windows import *
from numba.typed import List
U=2048
M=S//U
I=A//G
TILES=4096
@njit(cache=True)
def shortest(jobs,n):
    last=n//G;cost=np.empty(last);past=np.empty(last,np.int32)
    keep=np.zeros(last,np.bool_);gaps=np.empty(last,np.int32)
    for b in range(I):
        low=1.e99;stop=-1
        for j in range(b,last,I):
            val=0.;prev=-1
            if (j+1)*G>K:
                val=1.e99
                for t in range(j-I,max(-1,j-K//G-1),-I):
                    if cost[t]<val:val=cost[t];prev=t
            cost[j]=val+jobs[j];past[j]=prev
            if j*G>=n-K and cost[j]<low:low=cost[j];stop=j
        assert stop>=0
        while stop>=0:
            keep[stop]=True
            v=past[stop]
            gaps[stop]=(stop-v)*G if v>=0 else (stop+1)*G
            assert 0<gaps[stop]<=K
            stop=v
    chosen=np.flatnonzero(keep)
    return chosen,gaps[chosen]

def bound(ctr,e,source):
    high=bins(ctr,e)
    a=np.ceil(high/M).astype('i8')
    mask=(np.einsum('ij,ij->i',a,a)>2*U*U)|(e<MIN)
    a[mask]=0
    flag=(mask if source else np.ones(len(mask),bool))*U
    z=np.column_stack((a,flag))
    return z.astype('u2' if source else 'f4'),mask
