"""Leaf-box filter for the same nonincident edge/triangle predicate as collision."""
import numpy as np
from numba import njit,prange
from collision import hit


@njit
def one(v,edges,f,nodes):
    # Retain individual triangle bounds inside each BVH leaf.
    bounds=np.empty((len(f),6),v.dtype)
    for i in range(len(f)):
        a,b,c=f[i,0],f[i,1],f[i,2]
        for j in range(3):
            x,y,z=v[a,j],v[b,j],v[c,j]
            bounds[i,j]=min(x,y,z)
            bounds[i,j+3]=max(x,y,z)
    boxes=np.empty((len(nodes),6),v.dtype)
    for i in range(len(nodes)-1,-1,-1):
        right=nodes[i,0]
        if right:
            for k in range(3):
                boxes[i,k]=min(boxes[i+1,k],boxes[right,k])
                boxes[i,k+3]=max(boxes[i+1,k+3],boxes[right,k+3])
        else:
            start=nodes[i,2]
            for k in range(3):
                lo=bounds[start,k]
                hi=bounds[start,k+3]
                for s in range(start+1,start+nodes[i,3]):
                    lo=min(lo,bounds[s,k])
                    hi=max(hi,bounds[s,k+3])
                boxes[i,k]=lo
                boxes[i,k+3]=hi
    n=0
    for i in range(len(edges)):
        a,b=edges[i,0],edges[i,1]
        x0,x1=min(v[a,0],v[b,0]),max(v[a,0],v[b,0])
        y0,y1=min(v[a,1],v[b,1]),max(v[a,1],v[b,1])
        z0,z1=min(v[a,2],v[b,2]),max(v[a,2],v[b,2])
        k=0
        while k<len(nodes):
            disjoint=((x0>boxes[k,3])|(y0>boxes[k,4])|(z0>boxes[k,5])
                      |(x1<boxes[k,0])|(y1<boxes[k,1])|(z1<boxes[k,2]))
            if disjoint:
                k=nodes[k,1]
                continue
            if nodes[k,3]:
                start=nodes[k,2]
                for j in range(start,start+nodes[k,3]):
                    outside=((x0>bounds[j,3])|(y0>bounds[j,4])|(z0>bounds[j,5])
                             |(x1<bounds[j,0])|(y1<bounds[j,1])|(z1<bounds[j,2]))
                    if not outside and hit(v,a,b,f[j,0],f[j,1],f[j,2]):n+=1
            k+=1
    return n


@njit(parallel=True)
def sweep(x,e,f,b):
    n=np.empty(len(x),np.int64)
    for j in prange(len(x)):
        n[j]=one(x[j],e,f,b)
    return n


def counts(s,q):
    return sweep(q,s.edges,s.f,s.nodes)
