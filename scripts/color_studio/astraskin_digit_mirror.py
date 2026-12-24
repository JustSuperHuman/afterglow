"""Reverse the spatial query for moved faces against unmodified edge sets.
Run the exact same nonincident edge/triangle test in either order.
"""
from collision import hierarchy,refit,hit,Surface
import numpy as np
from numba import njit,prange

@njit(cache=True)
def reverse_count(q,edges,tri,nodes):
    boxes=refit(q,edges,nodes)
    n=0
    for r in range(len(tri)):
        a,b,c=tri[r,0],tri[r,1],tri[r,2]
        x0=min(q[a,0],q[b,0],q[c,0]);x1=max(q[a,0],q[b,0],q[c,0])
        y0=min(q[a,1],q[b,1],q[c,1]);y1=max(q[a,1],q[b,1],q[c,1])
        z0=min(q[a,2],q[b,2],q[c,2]);z1=max(q[a,2],q[b,2],q[c,2])
        k=0
        while k<len(boxes):
            if (x0>boxes[k,3] or y0>boxes[k,4] or z0>boxes[k,5] or
                x1<boxes[k,0] or y1<boxes[k,1] or z1<boxes[k,2]):
                k=nodes[k,1]
                continue
            count=nodes[k,3]
            if count:
                start=nodes[k,2]
                for j in range(start,start+count):
                    if hit(q,edges[j,0],edges[j,1],a,b,c):n+=1
            k+=1
    return n

@njit(cache=True,parallel=True)
def reverse_batch(q,edges,tri,nodes):
    out=np.empty(len(q),np.int64)
    for i in prange(len(q)):out[i]=reverse_count(q[i],edges,tri,nodes)
    return out

class Reverse:
    def __init__(self,b,f,e):
        nodes,order=hierarchy(b,e)
        self.nodes=nodes
        self.f=np.ascontiguousarray(f,np.int32)
        self.edges=np.ascontiguousarray(e,np.int32)
        self.tri=np.ascontiguousarray(e[order][:,[0,1,1]],np.int32)
        self.forward=Surface(b,self.f,self.edges)
    def pairs(self,q):
        return self.forward.pairs(q)
    def count(self,q):
        return reverse_batch(np.ascontiguousarray(q,np.float32),self.tri,self.f,self.nodes)
