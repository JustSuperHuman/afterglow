"""Visibility of residual crease faces under a full actor occlusion test."""
from astrawaist_denseresidual import *
from collision import refit,hierarchy

torch.set_num_threads(2)
set_num_threads(2)


@njit(cache=True)
def visibility(q,faces,nodes,target,dirs,points):
    boxes=refit(q,faces,nodes)
    result=np.zeros((len(target),len(dirs)),np.float64)
    for j in range(len(target)):
        i=target[j]
        aa=q[faces[i,0]]
        bb=q[faces[i,1]]
        cc=q[faces[i,2]]
        N=np.cross(bb-aa,cc-aa)*.5
        for di in range(len(dirs)):
            ray=dirs[di]
            area=N[0]*ray[0]+N[1]*ray[1]+N[2]*ray[2]
            if area<.0001:continue
            n=0
            for frac in points:
                origin=frac[0]*aa+frac[1]*bb+frac[2]*cc
                k=0;blocked=False
                while k<len(boxes) and not blocked:
                    t0=1.e-5;t1=5000.
                    for ai in range(3):
                        inv=1./ray[ai]
                        a=(boxes[k,ai]-origin[ai])*inv
                        b=(boxes[k,ai+3]-origin[ai])*inv
                        t0=max(t0,min(a,b));t1=min(t1,max(a,b))
                    if t1<t0:
                        k=nodes[k,1]
                        continue
                    start=nodes[k,2]
                    for c in range(start,start+nodes[k,3]):
                        if i==c:continue
                        v0=q[faces[c,0]]
                        e1=q[faces[c,1]]-v0
                        e2=q[faces[c,2]]-v0
                        w=np.cross(ray,e2)
                        det=w[0]*e1[0]+w[1]*e1[1]+w[2]*e1[2]
                        if abs(det)<1.e-13:continue
                        dv=origin-v0
                        u=(w[0]*dv[0]+w[1]*dv[1]+w[2]*dv[2])/det
                        if u<0. or u>1.:continue
                        v=np.cross(dv,e1)
                        b=(ray[0]*v[0]+ray[1]*v[1]+ray[2]*v[2])/det
                        if b<0. or u+b>1.:continue
                        t=(e2[0]*v[0]+e2[1]*v[1]+e2[2]*v[2])/det
                        if t>1.e-5:
                            blocked=True
                            break
                    k+=1
                if not blocked:n+=1
            result[j,di]=area*n/len(points)
    return result


def run(o):
    d=json.loads(path(o.who,o.chart,'triangles.json').read_text())
    a=ready(o.who,o.reference)
    r=Reader(a,o.timeline)
    report=d['records']
    rows=np.unique([s['row'] for s in report])
    region=np.flatnonzero((a.first>=a.offsets[0])&(a.first<a.offsets[-1]))
    # All body and clothing meshes can occlude a hidden crease.
    region=np.arange(len(a.p))
    s=Skin(a,region,normals=False)
    nodes,ordr=hierarchy(a.p,a.f)
    f=np.ascontiguousarray(a.f[ordr],np.int32)
    table={tuple(k):j for j,k in enumerate(f)}
    fi={g['index']:table[tuple(g['vertices'])]for g in d['triangles']}
    tt=np.arange(o.directions)+.31
    y=2.*tt/o.directions-1.
    phi=2.39996322972865*tt
    dr=np.column_stack((np.sqrt(1.-y*y)*np.sin(phi),y,np.sqrt(1.-y*y)*np.cos(phi)))
    pts=np.array([[1./3.]*3,[.73,.135,.135],[.135,.73,.135],[.135,.135,.73],
                  [.46,.46,.08],[.46,.08,.46],[.08,.46,.46]])
    for j in range(0,len(rows),9):
        subset=rows[j:j+9]
        m,c=read(a,r,subset)
        q=to_np(s.evaluate(m,c,False)[0]).astype(float)*1000.
        for k,p in zip(subset,q):
            snaps=[item for item in report if item['row']==k]
            indices=np.array([fi[item['face']] for item in snaps])
            v=visibility(np.ascontiguousarray(p),f,nodes,indices,dr,pts)
            for item,z in zip(snaps,v):
                best=z.argmax()
                item.update(visibleViews=int((z>0.).sum()),maxProjectedMM2=round(float(z.max()),6),
                         meanProjectedMM2=round(float(z.mean()),7),bestView=dr[best].round(4).tolist())
    for label,mask in [('reversed',lambda s:s['projection']<0),('collapsed',lambda s:s['area']<.1)]:
        sets=[s for s in report if mask(s)]
        worth=[s for s in sets if s['visibleViews']]
        print(label,len(sets),'visible',len(worth),'unseen',len(sets)-len(worth),flush=True)
        for g in sorted(worth,key=lambda s:-s['maxProjectedMM2'])[:13]:
            print('  ',g['row'],g['face'],g['visibleViews'],'of',o.directions,'max mm2',g['maxProjectedMM2'],
                  'direction',g['bestView'],flush=True)
    d['directions']=o.directions
    d['pointsPerTriangle']=len(pts)
    d['visibilityReference']=o.reference
    path(o.who,o.tag,'exposure.json').write_text(json.dumps(d,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tag')
    ap.add_argument('--chart',default='Stack179')
    ap.add_argument('--who',default='ms-color')
    ap.add_argument('--reference',default=HOST)
    ap.add_argument('--timeline',default='set178')
    ap.add_argument('--directions',type=int,default=512)
    run(ap.parse_args())
