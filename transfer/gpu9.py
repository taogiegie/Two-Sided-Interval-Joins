from core9 import *
import core9 as core

def start():
 os.chdir('G');g=p.Driver();os.chdir('..')
 return g
def recenter(V,shift):
 a=np.array(V[:,:2],order='C',copy=True).reshape(-1,V.shape[-1])
 if not shift:return a,0
 # Exact constant shift by Sterbenz. Exclude subnormal endpoint tests.
 lo=a.min(1);hi=a.max(1)
 mask=((lo>=1e-290)&(hi*.5<=lo))|((hi<=-1e-290)&(lo*.5>=hi))
 c=np.where(mask,a[:,0],0.)
 a-=c[:,None]
 return a,int(mask.sum())
