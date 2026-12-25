#include <cuda_runtime.h>
#include <cstdint>
#include <mma.h>
using namespace nvcuda;
using ll=long long;
using u32=unsigned long long;
struct Meta {int f,pos,n;};
struct Sel {int y,gap;};
struct Pair {int x,y,lo,hi;};

__device__ inline bool valid(const short *s,const short *q,int x,int y,const int *l,int ns){

 int a=threadIdx.x&15, h=0;
 #pragma unroll
 for(int k=0;k<80;k+=16){
   if(k+a<80)h+=int(s[ll(x)*80+k+a])*int(q[ll(y)*80+k+a]);
 }
 unsigned sub=65535u<<(threadIdx.x&16);
 #pragma unroll
 for(int j=8;j>0;j>>=1)h+=__shfl_xor_sync(sub,h,j);
 return h>=l[y];
}
// One bit per upper comparison. Each of 8 warps owns 16 query packets by 16 anchors.

__device__ __forceinline__ unsigned word(const half *v){
    return *reinterpret_cast<const unsigned*>(v);
}
__device__ __forceinline__ void step4(float *d,unsigned a0,unsigned a1,unsigned a2,unsigned a3,unsigned b0,unsigned b1){
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
__global__ void pack80(const half *c,const half *a,int m,int n,const Sel *sel,const int *lo,unsigned short *bits){
  int warp=threadIdx.x/32,lane=threadIdx.x&31,g=lane>>2,t=lane&3;

  int i=blockIdx.y*64+(warp/4)*32,j=blockIdx.x*64+(warp%4)*16;
  if(i>=m||j>=n)return;
  float f[2][1][2][4]={};
  #pragma unroll
  for(int k=0;k<80;k+=16){
    unsigned r[2][4],v[1][4];
    #pragma unroll
    for(int t0=0;t0<3;t0++){
      const half *p=t0<2?c+ll((i+t0*16<m?i+t0*16:i)+g)*80+t*2+k:a+ll((j+(t0-2)*16<n?j+(t0-2)*16:j)+g)*80+t*2+k;
      unsigned *w=t0<2?r[t0]:v[t0-2];
      w[0]=word(p);w[1]=word(p+640);w[2]=word(p+8);w[3]=word(p+648);
    }
    #pragma unroll
    for(int u=0;u<2;u++){
      #pragma unroll
      for(int l=0;l<1;l++){
        #pragma unroll
        for(int o=0;o<2;o++)step4(f[u][l][o],r[u][0],r[u][1],r[u][2],r[u][3],v[l][o],v[l][o+2]);
      }
    }
  }
  #pragma unroll
  for(int u=0;u<2;u++){
    #pragma unroll
    for(int k=0;k<2;k++){
      int row=i+u*16+g+k*8;
      float v=(row<m)?lo[sel[row].y]:1.e30f;
      #pragma unroll
      for(int l=0;l<1;l++){
        int col=j+l*16;
        const float *z=f[u][l][0],*w=f[u][l][1];
        unsigned score=((z[2*k]>=v)+2*(z[2*k+1]>=v)+256*(w[2*k]>=v)+512*(w[2*k+1]>=v))<<(t*2);
        score|=__shfl_xor_sync(~0u,score,1);
        score|=__shfl_xor_sync(~0u,score,2);
        if(row<m&&col<n&&!t)bits[ll(row)*((n+15)/16)+col/16]=score&(n-col>=16?65535u:(1u<<(n-col))-1);
      }
    }
  }
}
template<bool Bit>
__global__ void gate(int ns,int start,const float *scores,const Meta *src,const Meta *qry,
            const short *s,const short *q,const int *lo,const Sel *sel,u32 *count,Pair *out,int cap){
 int x=0,b=blockIdx.y;
 int row=blockIdx.x*blockDim.x+32*(threadIdx.x/32);
 int y=sel[b+start].y;

 if(row>=ns)return;
 int stride=(ns+15)/16;
 const unsigned short *ptr=(const unsigned short *)scores+ll(b)*stride+row/16;
 unsigned mask=ptr[0]|(row+16<ns?(unsigned(ptr[1])<<16):0);
 if(!mask)return;
 if(!(threadIdx.x&31))atomicAdd(count,(u32)__popc(mask));
  while(mask){
    unsigned rem=mask;
    #pragma unroll
    for(int g0=0;g0<1;g0++)
       if(((threadIdx.x&31)>>4)>g0) rem&=rem-1;
    int nth=__ffs(rem)-1;
    #pragma unroll
    for(int g0=0;g0<2;g0++)mask&=mask-1;
    if(nth<0)continue;
    x=row+nth;
    {

 int policy=sel[b+start].gap;
 int g=policy&2047, right=(policy>>16)&15, left=(policy>>20)&15;
 Meta a=src[x], z=qry[y]; int u=a.pos,t=z.pos,N=a.n,n=z.n;
 int bot=max(0,max(u+2001-N,t+2001-n)),top=min(min(u,t+79),g-1);
 if(bot>top)goto finish;
 bool failRight=false,failLeft=false; int extra=0;
 // An out-of-bounds neighbour always fails. Failing +r excludes d<K-r*A.
 // Failing -l excludes d>=l*A. Never skip a mandatory untested neighbour.
 if (right && bot+160*right<2001) {
   int s0=160*right;
   if(u+s0>=N || t+s0>=n || !valid(s,q,x+right,y+2*right,lo,ns))
     {failRight=true;bot=max(bot,2001-s0);}
   if(bot>top)goto finish;
 }
 if(left && top>=160*left){
   int s0=160*left;
   if(u<s0 || t<s0 || !valid(s,q,x-left,y-2*left,lo,ns))
     {failLeft=true;top=min(top,s0-1);}
   if(bot>top)goto finish;
 }

 if(!left||failLeft)extra=(policy>>11)&15;
 else if(failRight)extra=-((policy>>24)&15);
 if(extra && bot+160*extra>=0 && top+160*extra<2001) {
    int a0=160*extra;
    if(u+a0<0||t+a0<0||u+a0>=N||t+a0>=n||!valid(s,q,x+extra,y+2*extra,lo,ns))goto finish;
 }else extra=0;
 // At step h to the right, a failed cap forces d >= K-h*A.
 for(int h=1;h<=12;h++){
    if(h*160+bot>=2001)break; if(h==right||h==extra)continue;
    if(u+h*160>=N || t+h*160>=n || !valid(s,q,x+h,y+2*h,lo,ns)){
        bot=max(bot,2001-h*160);break;
    }
    
 }
 if(bot>top)goto finish;
 for(int h=1;h<=12 && h*160<=top;h++){
    if(h==left||h==-extra)continue; if(u<h*160 || t<h*160 || !valid(s,q,x-h,y-2*h,lo,ns)){
        top=min(top,h*160-1);break;
    }
    
 }
 if(bot>top)goto finish;
 int r=max(0,bot-t),end=min(79,n-2001+top-t);
 if(end<r)goto finish;
 if((threadIdx.x&15)==0){u32 p=atomicAdd(count+1,1);
 if(p<cap)out[p]=Pair{x,y,r,end};
    }}
    finish: ;
 }
}
__device__ inline ll rt(ll x){
 ll v=(ll)sqrt((double)x);
 while(v*v>x)--v;while((v+1)*(v+1)<=x)++v;return v;
}
__global__ void refine(const Pair *ps,const u32 *count,int countMax,const int *sx,const int *sy,
 const ll *mx,const ll *my,const Meta *src,const Meta *qry,int4 *out,u32 *nc,int cap){
 int b=blockIdx.x;if(b>=count[1]||b>=countMax)return;
 Pair p=ps[b];int r=threadIdx.x;
 if(r<p.lo||r>p.hi)return;
 int x=p.x,y=p.y;
 ll u=mx[x*2],e=mx[x*2+1],v=my[ll(y)*160+2*r],f=my[ll(y)*160+2*r+1];
 if(e>=10737418240000LL && f>=10737418240000LL){
    ll dot=0;
    #pragma unroll 8
    for(int a=0;a<400;a++)dot+=ll(sx[ll(x)*400+a])*sy[ll(y)*480+r+a];
    ll cov=dot*400-u*v;
    if(cov<=0||(cov/rt(e)+1)*1048576LL<rt(f)*995635LL)return;
 }
 u32 h=atomicAdd(nc,1);
 if(h<cap)out[h]=make_int4(qry[y].f,src[x].f,qry[y].pos+r,src[x].pos);
}
extern "C" int bit(int ns,int start,int b,const half *c,const half *a,float *bits,const Meta *src,const Meta *qry,const short *s,const short *q,const int *lo,const Sel *sel,u32 *count,Pair *out,int cap,void* stream){
 pack80<<<dim3((ns+63)/64,(b+63)/64),256,0,(cudaStream_t)stream>>>(c,a,b,ns,sel+start,lo,(unsigned short*)bits);
 gate<true><<<dim3((ns+255)/256,b),256,0,(cudaStream_t)stream>>>(ns,start,bits,src,qry,s,q,lo,sel,count,out,cap);
 return cudaGetLastError();
}
extern "C" int check(int n,const Pair *ps,const u32 *count,int countMax,const int *sx,const int *sy,const ll *mx,const ll *my,const Meta *src,const Meta *qry,int4 *out,u32 *nc,int cap,void* stream){
 refine<<<n,96,0,(cudaStream_t)stream>>>(ps,count,countMax,sx,sy,mx,my,src,qry,out,nc,cap);
 return cudaGetLastError();
}
