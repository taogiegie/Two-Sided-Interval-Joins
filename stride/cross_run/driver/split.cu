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


template<bool grid,bool pruning> __device__ __forceinline__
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
     int depth=31-__clz(j);
     int off=((2*(j-(1<<depth))+1)*K)>>(depth+1);
     int r=b-off;
     if(r>=L && !TEST(r))L=r+1;
     if(r<U && !TEST(r+K))U=r;
    }
    if(L>U)continue;
   }
   #undef TEST
   auto k=atomicAdd(cnt,1ULL);
   if(k<cap)out[k]=make_int4(q,2*f+h,w,w+lag);
  }
 }
}
#define KERNEL(NAME,G,C) extern "C" __global__ void NAME(const float*x,const float*y,const double2*mx,const double2*my,int nx,int ny,int N,int M,int K,int tau,int tests,int cap,unsigned long long*cnt,int4*out){cell<G,C>(x,y,mx,my,nx,ny,N,M,K,tau,tests,cap,cnt,out);}
KERNEL(Quick,false,false)
KERNEL(Cert,false,true)
KERNEL(Grid,true,false)
KERNEL(Strip,true,true)


// Two disjoint half warps each evaluate two common endpoints + seven pairs.
// input.y = 2*f + edge, output restores f. Only executed at W=400.
extern "C" __global__ void compact(const float *x,const float *y,const double2 *mx,const double2 *my,int N,int M,int K,int tau,int n,const int4 *in,unsigned long long *cnt,int4 *out){
 int i=(blockIdx.x*blockDim.x+threadIdx.x)>>4;
 if(i>=n)return;
 int lane=threadIdx.x&15;
 int4 p=in[i];int w=p.z,lag=p.w-w;
 int a=max(w-K+1,max(0,-lag)),b=min(w,min(M-W-K+1,N-W-K+1-lag));
 int L=a,U=b;
 int r=0,t=0;
 if(lane<2)t=lane?b:a+K-1;
 else {
  int j=lane/2,depth=31-__clz(j);
  int off=((2*(j-(1<<depth))+1)*K)>>(depth+1);
  r=b-off;t=r+(lane&1)*K;
 }
 if((lane<2||r>=a||(lane&1))&&t!=w){
  int ix=p.y*N+t+lag,iy=(2*p.x+(p.y&1))*M+t;
  if(!quick(x+ix,y+iy,mx[ix],my[iy],float(2.*(1.-tau/100.)+.006))){
   if(lane<2)L=b+1;
   else if(lane&1)U=r;
   else L=r+1;
  }
 }
 unsigned mask=65535u<<(threadIdx.x&16);
 for(int k=8;k;k>>=1){
  L=max(L,__shfl_xor_sync(mask,L,k));
  U=min(U,__shfl_xor_sync(mask,U,k));
 }
 if(!lane && L<=U){
  auto j=atomicAdd(cnt,1ULL);
  out[j]=make_int4(p.x,p.y/2,p.z,p.w);
 }
}

