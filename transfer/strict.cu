#include <cuda_runtime.h>
// Each thread owns one lag in one record pair. For each slab of B<=K
// possible run starts [a,b], [b,a+K-1] belongs to every run.
__device__ bool pass(const float *x,const float *y,double2 m,double2 n,int early){
 if(m.y<0||n.y<0)return false;
 if(m.y==0||n.y==0)return true;
 if(fabs(m.x*m.y)>128 || fabs(n.x*n.y)>128)return true;
 float d=0,ax=m.x,bx=m.y,ay=n.x,by=n.y;
 #pragma unroll 4
 for(int i=0;i<400;i++){
   int k=i*37%400;
   float v=(x[k]-ax)*bx-(y[k]-ay)*by;
   d+=v*v;
   if((i&31)==31 && d>.104f)return false;
 }
 return d<=.104f;
}
extern "C" __global__ void slabs(const float* x,const float* y,const double2* mx,const double2* my,int nx,int ny,int N,int M,int B,int tests,int early,int cap,unsigned long long *cnt,int4 *out){
 int f=blockIdx.y%nx,q=blockIdx.y/nx+blockIdx.z*(65535/nx);
 if(q>=ny)return;
 int lag=int(blockIdx.x*blockDim.x+threadIdx.x)-(M-2400);
 if(lag>N-2400)return;
 int lo=max(0,-lag),hi=min(M-2400,N-2400-lag);
 for(int a=lo;a<=hi;a+=B){
  int b=min(a+B-1,hi), mid=(a+2000+b)/2;
  for(int h=0;h<2;h++){
   int ix=(2*f+h)*N,iy=(2*q+h)*M;
   bool good=true;
   for(int r=0;r<tests;r++){
    int t=r==0?b:(r==1?a+2000:mid);
    int u=t+lag;
    if(!pass(x+ix+u,y+iy+t,mx[ix+u],my[iy+t],early)){good=false;break;}
   }
   if(good){
    auto k=atomicAdd(cnt,1ULL);
    if(k<cap)out[k]=make_int4(q,f,b,b+lag);
   }
  }
 }
}

extern "C" __global__ void stats(const double* a,double2* m,int N,float* small){
 int t=blockIdx.x*blockDim.x+threadIdx.x;
 if(t<N)small[blockIdx.y*N+t]=float(a[blockIdx.y*N+t]);
 if(t+400>N)return;
 int j=blockIdx.y*N+t;
 const double* x=a+j;
 double c=x[0],s=0,v=0;
 for(int i=1;i<400;i++){double d=x[i]-c;s+=d;v+=d*d;}
 double e=v-s*s/400.;
 double mean=c+s/400.;
 // SSE of original vector cannot exceed v. Bypass ill-conditioned means.
 m[j]=make_double2(mean,v<0.99e-12?-1.:(e>1e-13 && fabs(mean)<1.e8*sqrt(e)?__ddiv_rn(1.0,__dsqrt_rn(e)):0.));
}


__device__ bool quick(const float *x,const float *y,double2 m,double2 n,int early){
 if(m.y<0||n.y<0)return false;
 if(m.y==0||n.y==0)return true;
 if(fabs(m.x*m.y)>128 || fabs(n.x*n.y)>128)return true;
 float d=0,ax=m.x,bx=m.y,ay=n.x,by=n.y;
 #pragma unroll 4
 for(int i=0;i<400;i++){
   int k=i*37%400;
   float v=(x[k]-ax)*bx-(y[k]-ay)*by;
   d+=v*v;
   if((i&7)==7 && d>.104f)return false;
 }
 return d<=.104f;
}

extern "C" __global__ void cert(const float* x,const float* y,const double2* mx,const double2* my,int nx,int ny,int N,int M,int B,int tests,int early,int cap,unsigned long long *cnt,int4 *out){
 int f=blockIdx.y%nx,q=blockIdx.y/nx+blockIdx.z*(65535/nx);
 if(q>=ny)return;
 int lag=int(blockIdx.x*blockDim.x+threadIdx.x)-(M-2400);
 if(lag>N-2400)return;
 int lo=max(0,-lag),hi=min(M-2400,N-2400-lag);
 // grid mode aligns the common witness to a multiple of K minus one
 int a0=B?lo:(lo/2001)*2001;
 for(int base=a0;base<=hi;base+=2001){
  int a=max(base,lo),b=min(base+2000,hi),w=B?b:base+2000;
  for(int h=0;h<2;h++){
   int ix=(2*f+h)*N+lag,iy=(2*q+h)*M;
   #define TRY(t) quick(x+(ix+(t)),y+(iy+(t)),mx[ix+(t)],my[iy+(t)],1)
   if(!TRY(w))continue;
   if(tests && (w!=b && !TRY(b)))continue;
   if(tests && w!=a+2000 && !TRY(a+2000))continue;
   int L=a,U=b;
   for(int j=1;j<=tests && L<=U;j++){
    int depth=31-__clz(j);
    int off=((2*(j-(1<<depth))+1)*2001)>>(depth+1);
    int r=b-off,s=r+2001;
    if(r>=L && !TRY(r))L=r+1;
    if(s<=U+2000 && !TRY(s))U=r;
   }
   #undef TRY
   if(L<=U){
    auto k=atomicAdd(cnt,1ULL);
    if(k<cap)out[k]=make_int4(q,f,w,w+lag);
   }
  }
 }
}
extern "C" __global__ void auditpass(const float* x,const float* y,const double2* mx,const double2* my,int *out,int n){
 int j=blockIdx.x*blockDim.x+threadIdx.x;if(j>=n)return;
 int t=400*j;out[j]=int(pass(x+t,y+t,mx[t],my[t],1))+2*int(quick(x+t,y+t,mx[t],my[t],1));
}

