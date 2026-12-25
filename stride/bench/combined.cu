#include <cuda_runtime.h>
extern "C" __global__ void stats(const double* a,double2* m,int N,float* small){
 int t=blockIdx.x*blockDim.x+threadIdx.x;
 if(t<N)small[blockIdx.y*N+t]=float(a[blockIdx.y*N+t]);
 if(t+W>N)return;
 int j=blockIdx.y*N+t;
 const double* x=a+j;
 double c=x[0],s=0,v=0;
 for(int i=1;i<W;i++){double d=x[i]-c;s+=d;v+=d*d;}
 double e=v-s*s/double(W);
 double mean=c+s/double(W);
 // SSE of original vector cannot exceed v. Bypass ill-conditioned means.
 m[j]=make_double2(mean,v<0.99e-12?-1.:(e>1e-13 && fabs(mean)<1.e8*sqrt(e)?__ddiv_rn(1.0,__dsqrt_rn(e)):0.));
}


__device__ __forceinline__ bool quick(const float *x,const float *y,double2 m,double2 n,float limit){
 if(m.y<0||n.y<0)return false;
 if(m.y==0||n.y==0)return true;
 if(fabs(m.x*m.y)>128 || fabs(n.x*n.y)>128)return true;
 float d=0,ax=m.x,bx=m.y,ay=n.x,by=n.y;
 #pragma unroll 4
 for(int i=0;i<W;i++){
   // 37 is prime. Use a permutation even when W is a multiple of 37.
   constexpr int stride = (W % 37 == 0) ? 1 : 37;
   int k = (i * stride) % W;
   float v=(x[k]-ax)*bx-(y[k]-ay)*by;
   d+=v*v;
   if((i&7)==7 && d>limit)return false;
 }
 return d<=limit;
}


template<bool grid,bool pruning,int strategy> __device__ __forceinline__
void cell(const float *x,const float *y,const double2* mx,const double2* my,
 int nx,int ny,int N,int M,int K,int tau,int tests,int cap,unsigned long long* cnt,int4* out){
 int f=blockIdx.y%nx, q=blockIdx.y/nx+blockIdx.z*(65535/nx);
 if(q>=ny)return;
 int A=N-W-K+1,D=M-W-K+1;
 int tid=blockIdx.x*blockDim.x+threadIdx.x;
 if(tid>(grid?N-W:A+D))return;
 float limit=float(2.*(1.-tau/100.)+.006);
 int lo=grid?0:max(0,D-tid),hi=grid?D:min(D,A+D-tid);
 for(int base=lo;base<=hi;base+=K){
  int w=grid?base+K-1:min(base+K-1,hi);
  int lag=grid?tid-w:tid-D;
  if(lag < -D || lag>A)continue;
  int a=grid?max(base,-lag):base;
  int b=grid?min(min(D,base+K-1),A-lag):w;
  if(b<a)continue;
  for(int h=0;h<2;h++){
   int ix=(2*f+h)*N+lag,iy=(2*q+h)*M;
   #define TEST(t) quick(x+(ix+(t)),y+(iy+(t)),mx[ix+(t)],my[iy+(t)],limit)
   if(!TEST(w))continue;
   if(pruning){
    if(w!=b && !TEST(b))continue;
    if(w!=a+K-1 && !TEST(a+K-1))continue;
    int L=a,U=b;
    for(int j=1;j<=tests && L<=U;j++){
     int j2=strategy==1?tests-j+1:j; int depth=31-__clz(j2);
     int off=((2*(j2-(1<<depth))+1)*K)>>(depth+1);
     if(strategy==2)off=j;
     if(strategy==5)off=(j*K)/(tests+1);
     int r=b-off;
     if(strategy!=4 && r>=L && !TEST(r))L=r+1;
     if(strategy!=3 && r<U && !TEST(r+K))U=r;
    }
    if(L>U)continue;
   }
   #undef TEST
   auto k=atomicAdd(cnt,1ULL);
   if(k<cap)out[k]=make_int4(q,f,w,w+lag);
  }
 }
}
#define KERNEL(NAME,G,C,S) extern "C" __global__ void NAME(const float*x,const float*y,const double2*mx,const double2*my,int nx,int ny,int N,int M,int K,int tau,int tests,int cap,unsigned long long*cnt,int4*out){cell<G,C,S>(x,y,mx,my,nx,ny,N,M,K,tau,tests,cap,cnt,out);}
KERNEL(Strip,true,true,0)
KERNEL(Grid,true,false,0)
KERNEL(Fine,true,true,1)
KERNEL(Cluster,true,true,2)
KERNEL(Left,true,true,3)
KERNEL(Right,true,true,4)
KERNEL(Linear,true,true,5)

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
