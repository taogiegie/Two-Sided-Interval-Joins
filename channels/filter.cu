// W is fixed at 400 and input samples are signed 16-bit. All window moments
// fit int64. Form both threshold products as exact unsigned 128-bit pairs.
typedef long long i64;
typedef unsigned long long U;
static __device__ __forceinline__ bool passed(i64 c,i64 e,i64 f) {
    if (c<=0 || e<=0 || f<=0) return false;
    U a=(U)e*361ULL, b=(U)f, d=(U)c*400ULL, g=(U)c;
    U hi=__umul64hi(a,b), other=__umul64hi(d,g);
    return hi<other || (hi==other && a*b<=d*g);
}
static __device__ __forceinline__ bool test_edge(
    const short* __restrict__ X,const short* __restrict__ Q,
    int N,int i,int j,int u,int t) {
    const short *xa=X+i*N+u, *xb=X+j*N+u;
    const short *ya=Q+i*N+t, *yb=Q+j*N+t;
    int sx=0,sy=0;
    i64 xx=0,yy=0,xy=0;
    #pragma unroll 8
    for (int h=0;h<400;++h) {
        int x=(int)xa[h]-xb[h], y=(int)ya[h]-yb[h];
        sx+=x;sy+=y;xx+=(i64)x*x;yy+=(i64)y*y;xy+=(i64)x*y;
    }
    return passed(400*xy-(i64)sx*sy,400*xx-(i64)sx*sx,400*yy-(i64)sy*sy);
}
extern "C" __global__ void mark(
    const short* X,const short* Q,const int* edges,const int* positions,
    int N,int C,int slots,U* adj) {
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p>=slots)return;
    int i=edges[blockIdx.y*2],j=edges[blockIdx.y*2+1];
    int u=positions[2*p],t=positions[2*p+1];
    if(test_edge(X,Q,N,i,j,u,t)) {
        atomicOr(adj+p*C+i,1ULL<<j);
        atomicOr(adj+p*C+j,1ULL<<i);
    }
}

// Only this thread owns row and tried for its position after mark is done.
static __device__ __forceinline__ bool cross(
    const short* X,const short* Q,int N,int i,int v,int u,int t,
    U* row,U* tried,int& extra) {
    U bit=1ULL<<v;
    if(!(tried[i]&bit)) {
        tried[i]|=bit;tried[v]|=1ULL<<i;
        ++extra;
        if(test_edge(X,Q,N,i,v,u,t)) {
            row[i]|=bit;row[v]|=1ULL<<i;
        }
    }
    return (row[i]&bit)!=0;
}
static __device__ __forceinline__ bool complete(
    const short* X,const short* Q,int N,int C,int u,int t,
    U* row,U* tried,int& extra) {
    for(int i=0;i<C;i++)tried[i]=0;
    // Groups {0,1,4,5,...} and {2,3,6,7,...}. Iterate only seed edges.
    for(int i=0;i<C;i++) {
        U group=(i&2)?0xccccccccccccccccULL:0x3333333333333333ULL;
        U left=row[i]&group;
        while(left) {
            int j=__ffsll((i64)left)-1;
            left&=left-1;
            if(j<=i)continue;
            for(int v=0;v<C;v++) {
                if(!((i^v)&2))continue;
                U bit=1ULL<<v;
                if((tried[j]&bit)&&!(row[j]&bit))continue;
                if(cross(X,Q,N,i,v,u,t,row,tried,extra) &&
                   cross(X,Q,N,j,v,u,t,row,tried,extra))return true;
            }
        }
    }
    return false;
}
extern "C" __global__ void triangles(
    const short* X,const short* Q,const int* positions,int N,int C,int slots,
    int ext,int seeded,U* adj,U* seen,int* out) {
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p>=slots)return;
    U* row=adj+p*C;
    int hits=0;
    for(int i=0;i<C;i++)hits+=__popcll(row[i]);
    if(!hits)return;
    atomicAdd(out,hits/2);
    int u=positions[2*p],t=positions[2*p+1];
    bool found=false;
    for(int i=0;i<C&&!found;i++) {
        U left=row[i];
        while(left) {
            int j=__ffsll((i64)left)-1;
            left&=left-1;
            if(j>i && (row[i]&row[j])) {found=true;break;}
        }
    }
    if(!found && seeded) {
        int extra=0;
        found=complete(X,Q,N,C,u,t,row,seen+p*C,extra);
        atomicAdd(out+1,extra);
    }
    if(found) {
        atomicAdd(out+2,1);
        atomicExch(out+3+u-t+ext,1);
    }
}
