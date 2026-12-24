"""Optional GPU path for the editor's mesh audits. Same predicate as collision.hit.
Works with the NVRTC shipped with the CUDA PyTorch wheel. No build step.
"""
from functools import lru_cache
import os
import numpy as np
import torch

_SOURCE=r"""
__device__ __forceinline__ float3 lo3(const float3 a,const float3 b){
    return make_float3(fminf(a.x,b.x),fminf(a.y,b.y),fminf(a.z,b.z));
}
__device__ __forceinline__ float3 hi3(const float3 a,const float3 b){
    return make_float3(fmaxf(a.x,b.x),fmaxf(a.y,b.y),fmaxf(a.z,b.z));
}
__device__ __forceinline__ float3 sub3(const float3 a,const float3 b){
    return make_float3(a.x-b.x,a.y-b.y,a.z-b.z);
}
__device__ __forceinline__ float dot3(const float3 a,const float3 b){
    return a.x*b.x+a.y*b.y+a.z*b.z;
}
__device__ __forceinline__ float3 cross3(const float3 a,const float3 b){
    return make_float3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);
}

struct Box {float3 low,high;};
extern "C" __global__ void colorRefit(
    const float3* __restrict__ p,const int3* __restrict__ tri,const int4* __restrict__ tree,
    const int* __restrict__ byLevel,Box* boxes,int verts,int nodes,int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    p+=blockIdx.y*verts;
    boxes+=blockIdx.y*nodes;
    const int k=byLevel[i];
    const int4 a=tree[k];
    Box out;
    if(a.x==0){
        out.low=out.high=p[tri[a.z].x];
        for(int j=a.z;j<a.z+a.w;++j){
            int3 h=tri[j];
            float3 v=p[h.x],w=p[h.y],u=p[h.z];
            out.low=lo3(lo3(v,w),lo3(u,out.low));
            out.high=hi3(hi3(v,w),hi3(u,out.high));
        }
    }else{
        const Box l=boxes[k+1],r=boxes[a.x];
        out.low=lo3(l.low,r.low);
        out.high=hi3(l.high,r.high);
    }
    boxes[k]=out;
}

__device__ __forceinline__ bool crosses(const float3* p, int2 ab, float3 start, float3 s,int3 h) {
    if(ab.x==h.x||ab.x==h.y||ab.x==h.z||ab.y==h.x||ab.y==h.y||ab.y==h.z)return false;
    float3 c=p[h.x],u=sub3(p[h.y],c),v=sub3(p[h.z],c),pvec=cross3(s,v);
    float det=dot3(u,pvec);
    if(fabsf(det)<1e-15)return false;
    float3 t=sub3(start,c);
    float x=dot3(t,pvec)/det;
    if(x<=1e-7||x>=.9999999)return false;
    float3 q=cross3(t,u);
    float y=dot3(s,q)/det;
    if(y<=1e-7||x+y>=.9999999)return false;
    float z=dot3(v,q)/det;
    return z>1e-6&&z<.999999;
}

extern "C" __global__ void colorPairs(
    const float3* __restrict__ p,const int3* __restrict__ tri,const int4* __restrict__ tree,
    const Box* __restrict__ boxes,const int2* __restrict__ edges,
    const int* __restrict__ rank,int* __restrict__ hits,int2* __restrict__ data,
    int verts,int nodes,int rays,int capacity) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=rays)return;
    p+=blockIdx.y*verts;
    boxes+=blockIdx.y*nodes;
    const int2 ab=edges[i];
    float3 start=p[ab.x],end=p[ab.y];
    float3 low=lo3(start,end),high=hi3(start,end),s=sub3(end,start);
    for(int k=0;k<nodes;){
        Box b=boxes[k];
        int4 a=tree[k];
        if(low.x>b.high.x||low.y>b.high.y||low.z>b.high.z||
           high.x<b.low.x||high.y<b.low.y||high.z<b.low.z) {
            k=a.y;
            continue;
        }
        for(int j=a.z;j<a.z+a.w;++j){
            if(crosses(p,ab,start,s,tri[j])){
                int slot=atomicAdd(hits+blockIdx.y,1);
                if(slot<capacity)data[blockIdx.y*capacity+slot]=make_int2(rank[i],j);
            }
        }
        ++k;
    }
}
"""

@lru_cache
def kernels():
    # Include-path discovery in the Windows wheel requires a root even for
    # self-contained source. No toolkit headers are used in the kernels.
    from torch.utils import cpp_extension
    if not cpp_extension.CUDA_HOME:
        cpp_extension.CUDA_HOME=os.path.dirname(torch.__file__)
    return [torch.cuda._compile_kernel(_SOURCE,name,nvcc_options=['--fmad=false'])
            for name in ['colorRefit','colorPairs']]
class FastSurface:
    """Refit levels in parallel. Reorder queries for coherent BVH traversal."""
    def __init__(self,surf):
        self.fit,self.cast=kernels()
        def upload(v):
            return torch.as_tensor(np.ascontiguousarray(v,np.int32),device='cuda')
        self.surf=surf
        nodes=surf.nodes
        self.tree=upload(nodes)
        self.tri=upload(surf.f)
        todo=np.zeros(1,dtype=int)
        levels=[]
        while len(todo):
            levels.append(upload(todo))
            child=todo[nodes[todo,0]!=0]
            todo=np.stack([child+1,nodes[child,0]],axis=1).ravel()
        self.levels=levels[::-1]
        vertex_count=1+int(max(surf.f.max(),surf.edges.max()))
        first=np.full(vertex_count,len(surf.f),np.int32)
        for col in surf.f.T:
            np.minimum.at(first,col,np.arange(len(col),dtype=np.int32))
        order=np.argsort(first[surf.edges].min(1),kind='stable')
        self.bound=vertex_count
        self.edges=upload(surf.edges[order])
        self.order=upload(order)

    def record(self,v,capacity=512):
        v=torch.as_tensor(v,device='cuda',dtype=torch.float32).contiguous()
        batch,verts,xyz=v.shape
        if verts<self.bound or xyz!=3:raise ValueError('mismatched surface')
        h,n=len(self.tree),len(self.edges)
        boxes=torch.empty((batch,h,6),device=v.device,dtype=v.dtype)
        hits=torch.zeros(batch,device=v.device,dtype=torch.int32)
        def launch(fun,count,args):
            fun(grid=((count+127)//128,batch,1),block=(128,1,1),args=args)
        for rows in self.levels:
            launch(self.fit,len(rows),[v,self.tri,self.tree,rows,boxes,verts,h,len(rows)])
        # Preserve the full set if a contact-heavy pose outgrows the buffer.
        while True:
            data=torch.empty((batch,capacity,2),device=v.device,dtype=torch.int32)
            launch(self.cast,n,[v,self.tri,self.tree,boxes,self.edges,self.order,hits,data,verts,h,n,capacity])
            counts=hits.cpu().numpy()
            peak=int(counts.max())
            if capacity==0 or peak<=capacity:break
            capacity=peak
            hits.zero_()
        out=data[:,:peak].contiguous().cpu().numpy()
        for j in np.flatnonzero(counts):
            row=out[j,:counts[j]]
            if len(row)>1:row[:]=row[np.lexsort((row[:,1],row[:,0]))]
        return counts,out

    def count(self,v):
        return self.record(v,0)[0]

    def verify(self,v):
        from barrier import record
        x=torch.as_tensor(v,dtype=torch.float32).contiguous()
        counts,data=self.record(x,1)
        surf=self.surf
        rows,truth=record(x.cpu().numpy(),surf.edges,surf.f,surf.nodes,max(int(counts.max())+100,512))
        np.testing.assert_array_equal(counts,rows)
        for j,c in enumerate(rows):
            np.testing.assert_array_equal(data[j,:c],truth[j,:c])
        print('CPU/GPU exact match',len(x),'poses',len(surf.edges),'edges',sum(counts),'pairs',flush=True)

