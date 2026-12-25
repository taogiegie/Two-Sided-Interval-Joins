from make import *
a=ingest(1)
# Combinatorial multi-view archive with at most two channels shared per group.
import itertools
groups=[]
for g in itertools.combinations(range(16),4):
 if all(len(set(g)&set(other))<=2 for other in groups):groups.append(g)
 if len(groups)==24:break
X=[];Y=[];id=[];lag=[];rng=np.random.default_rng(23331)
for t in range(0,len(a)-4096,4097):
 for g in groups:
  x=np.diff(a[t:t+4097,list(g)].T)
  q=len(Y);o=101+(q*79)%211
  y=x[:,o:o+3696].copy();y+=rng.normal(size=y.shape)*.02*y.std(1)[:,None]
  lag.append(o);id.append(-1 if (t//4097)%5==0 else len(X));Y.append(diff(y))
  if id[-1]>=0:X.append(diff(x))
write('many',X,Y,id,lag)
# Mixed archive derived from four fixed tasks
allx=[];ally=[];tar=[];ls=[]
for k in ['motion','gas','power','pam']:
 z=np.load(k+'4096.npz')
 tar.extend(np.where(z['id']<0,-1,z['id']+len(allx)));ls.extend(z['lag'])
 allx.extend(z['X']);ally.extend(z['Y'])
write('mixed',allx,ally,tar,ls)
