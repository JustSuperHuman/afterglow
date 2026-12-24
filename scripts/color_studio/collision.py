"""Geometric self-intersection test. Test unique edges against nonincident triangles.
Refit a bind-space hierarchy to each pose so ray tests do not depend on shading normals.
"""
import numpy as np
from numba import njit,prange,set_num_threads

def hierarchy(p,f):
    coords=p[f].mean(1)
    nodes=[]
    order=[]
    def rec(tris):
        k=len(nodes)
        nodes.append(None)
        count=len(tris)
        if count<=6:
            nodes[k]=[0,k+1,len(order),count]
            order.extend(tris.tolist())
            return
        pts=coords[tris]
        axis=np.ptp(pts,axis=0).argmax()
        split=len(tris)//2
        sub=np.argpartition(pts[:,axis],split)
        rec(tris[sub[:split]])
        second=len(nodes)
        rec(tris[sub[split:]])
        nodes[k]=[second,len(nodes),0,0]
    rec(np.arange(len(f)))
    return np.asarray(nodes,np.int32),np.array(order,np.int32)


@njit(cache=True)
def refit(p,tri,nodes):
    boxes=np.empty((len(nodes),6),p.dtype)
    for k in range(len(nodes)-1,-1,-1):
        right=nodes[k,0]
        if not right:
            begin=nodes[k,2]
            for c in range(3):
                low=p[tri[begin,0],c]
                high=low
                for i in range(begin,begin+nodes[k,3]):
                    for j in range(3):
                        v=p[tri[i,j],c]
                        low=min(low,v)
                        high=max(high,v)
                boxes[k,c]=low;boxes[k,c+3]=high
        else:
            for c in range(3):
                boxes[k,c]=min(boxes[k+1,c],boxes[right,c])
                boxes[k,c+3]=max(boxes[k+1,c+3],boxes[right,c+3])
    return boxes


@njit(inline='always')
def hit(p,a,b,c,d,e):
    if a==c or a==d or a==e or b==c or b==d or b==e:return False
    sx=p[b,0]-p[a,0];sy=p[b,1]-p[a,1];sz=p[b,2]-p[a,2]
    ux=p[d,0]-p[c,0];uy=p[d,1]-p[c,1];uz=p[d,2]-p[c,2]
    vx=p[e,0]-p[c,0];vy=p[e,1]-p[c,1];vz=p[e,2]-p[c,2]
    px=sy*vz-sz*vy;py=sz*vx-sx*vz;pz=sx*vy-sy*vx
    det=ux*px+uy*py+uz*pz
    if abs(det)<1e-15:return False
    tx=p[a,0]-p[c,0];ty=p[a,1]-p[c,1];tz=p[a,2]-p[c,2]
    v=(tx*px+ty*py+tz*pz)/det
    if v<=1e-7 or v>=.9999999:return False
    qx=ty*uz-tz*uy;qy=tz*ux-tx*uz;qz=tx*uy-ty*ux
    w=(sx*qx+sy*qy+sz*qz)/det
    if w<=1e-7 or v+w>=.9999999:return False
    t=(vx*qx+vy*qy+vz*qz)/det
    return 1e-6<t<.999999


@njit(cache=True)
def crossings(p,edges,tri,nodes,record):
    boxes=refit(p,tri,nodes)
    n=0
    for l in range(len(edges)):
        a,b=edges[l]
        x0=min(p[a,0],p[b,0]);x1=max(p[a,0],p[b,0])
        y0=min(p[a,1],p[b,1]);y1=max(p[a,1],p[b,1])
        z0=min(p[a,2],p[b,2]);z1=max(p[a,2],p[b,2])
        k=0
        while k<len(boxes):
            if (x0>boxes[k,3] or y0>boxes[k,4] or z0>boxes[k,5]
                or x1<boxes[k,0] or y1<boxes[k,1] or z1<boxes[k,2]):
                k=nodes[k,1]
                continue
            cnt=nodes[k,3]
            if cnt:
                start=nodes[k,2]
                for s in range(start,start+cnt):
                    if hit(p,a,b,tri[s,0],tri[s,1],tri[s,2]):
                        if n<len(record):
                            record[n,0]=l;record[n,1]=s
                        n+=1
            k+=1
    return n


@njit(cache=True,parallel=True)
def batched(v,edges,f,nodes):
    totals=np.zeros(len(v),np.int64)
    for i in prange(len(v)):
        totals[i]=crossings(v[i],edges,f,nodes,np.zeros((0,2),np.int32))
    return totals


class Surface:
    def __init__(self,p,f,edges=None):
        self.nodes,self.order=hierarchy(p,f)
        self.f=np.ascontiguousarray(f[self.order],np.int32)
        if edges is None:
            edges=np.unique(np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),1),axis=0)
        self.edges=np.ascontiguousarray(edges,np.int32)
    def pairs(self,v):
        buf=np.zeros((8192,2),np.int32)
        total=crossings(np.ascontiguousarray(v,np.float32),self.edges,self.f,self.nodes,buf)
        if total>len(buf):
            buf=np.empty((total,2),np.int32)
            crossings(np.ascontiguousarray(v,np.float32),self.edges,self.f,self.nodes,buf)
        return self.edges[buf[:total,0]],self.f[buf[:total,1]]
    def count(self,v):
        return batched(np.ascontiguousarray(v,np.float32),self.edges,self.f,self.nodes)


def evaluate_patches(a,base,tag,groups,side='Left',limit=40):
    from studio import Skin,to_np
    from domain import Patch
    report={}
    for group in groups:
        patch=Patch(a,group,side)
        rows=patch.selection(a,limit=limit)
        mesh=Skin(a,patch.ix,normals=False)
        surf=Surface(patch.p,patch.faces,patch.edges)
        counts=[]
        for i in range(0,len(rows),24):
            ids=rows[i:i+24]
            v,_=mesh.evaluate(a.m[ids],a.coefs[ids],False)
            counts.extend(surf.count(to_np(v)).tolist())
        counts=np.array(counts)
        pure=counts[rows>=a.n_original]
        _,ix=np.unique(rows[rows>=a.n_original],return_index=True)
        print(a.who,tag,side,group,'poses with intersections',int((counts>0).sum()),'hits',int(counts.sum()),'max',int(counts.max()),a.labels[rows[counts.argmax()]],'hinges',pure[ix],flush=True)
        report[group]=dict(total=int(counts.sum()),hits=counts.tolist(),poses=rows.tolist())
    return report

if __name__=='__main__':
    import argparse
    from studio import Model, W, PAIR
    from rig import prepare
    from fit import apply_patch,pathof
    from motion import hinges
    import json
    set_num_threads(9)
    p=argparse.ArgumentParser()
    p.add_argument('tags',nargs='+')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--groups',nargs='+',default=['Elbow','Knee'])
    p.add_argument('--side',default='Left')
    p.add_argument('--limit',type=int,default=56)
    args=p.parse_args()
    for who in [args.who] if args.who else PAIR:
        for tag in args.tags:
            if tag=='baseline':
                a=Model(who).load()
                a.n_original=len(a.m)
                angles=[15,35,45,60,65,75,80,85,95,110,115,125,130,135,145,150,155]
                a.m=np.concatenate([a.m,hinges(a,angles)])
                a.labels.extend(f'hinge-{i}' for i in angles)
                a.set_weights()
            else:
                a=prepare(who)
                for d in pathof(tag,a).glob('*.npz'):apply_patch(a,d)
            res=evaluate_patches(a,None,tag,args.groups,args.side,args.limit)
            (W/'metrics'/f'{who}-{tag}-{args.side}-collision.json').write_text(json.dumps(res))
            del a
