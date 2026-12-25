// Concatenated with probe.cu. Packet gives one edge and a witness (q,f,t,u).
// All length-K runs credited to it start in [t-K+1,t] intersected with I_lag.
// A rejection removes that witness only, never other credits on its diagonal.
extern "C" __global__ void sieve(const float*x,const float*y,const double2*mx,const double2*my,
 int N,int M,int edge,const int4* z,int n,unsigned long long *count,int4*out){
 int id=blockIdx.x*blockDim.x+threadIdx.x;
 if(id>=n)return;
 int4 row=z[id];int f=row.y,q=row.x,w=row.z,lag=row.w-w;
 const int K=2001;
 int a=max(max(0,-lag),w+1-K),b=min(min(M-W+1-K,N-W+1-K-lag),w);
 if(a>b)return;
 int ix=(2*f+edge)*N+lag,iy=(2*q+edge)*M;
 #define PR(t) quick(x+(ix+(t)),y+(iy+(t)),mx[ix+(t)],my[iy+(t)],float(2.*(1.-95./100.)+.006))
 if(!PR(w))return;
 if(w!=b && !PR(b))return;
 if(w!=a+K-1 && !PR(a+K-1))return;
 int L=a,U=b;
 #pragma unroll 1
 for(int j=1;j<=7 && L<=U;j++){
   int d=31-__clz(j),r=b-(((2*(j-(1<<d))+1)*K)>>(d+1));
   if(r>=L && !PR(r)) L=r+1;
   if(r<U && !PR(r+K)) U=r;
 }
 #undef PR
 if(L<=U)out[atomicAdd(count,1ULL)]=row;
}
