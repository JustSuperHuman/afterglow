"""Find both local creases and skin-to-skin contacts in extended anatomical regions.
Keep pose labels, raw contact counts and the material coordinates of each pair.
"""
from elastic import *
from closest import evaluate
from barrier import record

def whole(a,group,side):
    x,y,z=a.p.T
    u=x if side=='Left'else -x
    use=(a.first>=a.offsets[1])&(a.first<a.offsets[4])
    if group=='Shoulder':
        # Include the whole pec, not just the outer shoulder or armpit.
        mask=(y>a.hh-.375)&(u>-.120)&(u<a.elbow+.031)
    elif group=='Collar':
        # Include the underside of the jaw and the entire upper trunk.
        # Exclude the eyes, lips and the internal mouth from this surface.
        h=a.head('Head')
        use=a.first<a.offsets[4]
        mask=(np.abs(x)<.219)&(y>a.hh-.162)&(y<h[1]+.076)&((z<h[2]+.047)|(y<h[1]-.025))
    elif group=='Pelvis':mask=(y>a.hy-.421)&(y<a.hy+.350)
    elif group=='Foot':mask=(y<.216)&(u>.0)
    elif group=='Wrist':mask=u>a.hand-.16
    else:raise KeyError(group)
    ids=np.where(use&mask)[0]
    lut=np.full(len(x),-1)
    lut[ids]=np.arange(len(ids))
    keep=lut[a.f]
    return ids,keep[(keep>=0).all(1)]

def sink(a,group,side,ids,f):
    """Approximate depth from limb to trunk in the broad contact zone.
    Signed closest points at cut boundaries are unreliable. Reject those.
    """
    x,y,z=a.p[ids].T
    u=x if side=='Left'else -x
    if group=='Shoulder':
        split=a.head(side+'Arm')[0]*(1 if side=='Left'else -1)
        active=(u>split+.042)
        wall=(u<split-.009)
        def inside(near):
            loc=near[:,:,0]*(1 if side=='Left'else -1)
            return (loc>-.084)&(loc<split-.022)&(near[:,:,1]>a.hh-.341)
    elif group=='Pelvis':
        active=(y<a.hy-.076)
        wall=(y>a.hy+.036)
        def inside(near):return (near[:,:,1]>a.hy+.050)&(near[:,:,1]<a.hy+.324)
    else:return None
    faces=f[wall[f].all(1)]
    target=Surface(a.p[ids],faces)
    # Determine whether a nearest point lies near a material boundary.
    from scipy.spatial import cKDTree
    wall_ids=np.where(wall)[0]
    def run(Q):
        ans=[]
        for j in range(0,len(Q),14):
            q=Q[j:j+14]
            A=q[:,active]
            hit=evaluate(q,target.f,target.nodes,A)
            I=np.where(hit[:,:,0]<0)
            near=A[I]-hit[I][:,1:]*hit[I][:,:1]
            valid=np.ones(len(near),bool)
            for b in np.unique(I[0]):
                choose=I[0]==b
                tree=cKDTree(q[b,wall])
                closest_ids=wall_ids[tree.query(near[choose])[1]]
                valid[choose]=inside(a.p[ids[closest_ids]][None])[0]
            depth=np.zeros_like(hit[:,:,0])
            ii,jj=I
            depth[ii[valid],jj[valid]]=-hit[ii[valid],jj[valid],0]
            ans.extend(np.max(depth,axis=1))
        return np.array(ans)
    return run

def identify(a,group,side,mm,ww,rows,depth=True):
    ids,f=whole(a,group,side)
    surf=Surface(a.p[ids],f)
    skin=Skin(a,ids,normals=False)
    raw=1000.*a.p[ids]
    summary={}
    advance=sink(a,group,side,ids,f) if depth else None
    t0=time.monotonic()
    for k in range(0,len(rows),30):
        sel=rows[k:k+30]
        v=to_np(skin.evaluate(mm[sel],ww[sel],False)[0])*1000.
        hits,index=record(v,surf.edges,surf.f,surf.nodes,2400)
        contact=np.flatnonzero(hits)
        if not len(contact):continue
        lengths=advance(v[contact]) if advance else np.zeros(len(contact))
        for i,d in zip(contact,lengths):
            if hits[i]>2400:e,t=surf.pairs(v[i])
            else:
                edge,face=index[i,:hits[i]].T
                e=surf.edges[edge];t=surf.f[face]
            p=raw[e].mean(1);q=raw[t].mean(1)
            gap=np.linalg.norm(p-q,axis=1)
            s=int(np.argmax(gap))
            summary[int(sel[i])]=dict(count=len(e),span=round(float(gap[s]),2),depth=round(float(d),2),
                short=int((gap<108.).sum()),medium=int(((gap>=108)&(gap<215.)).sum()),
                points=np.stack([p[s],q[s]]).round().astype(int).tolist())
        if k and k%600==0:print(side+group,k,len(summary),round(time.monotonic()-t0,2),flush=True)
    return summary

def analyze(opt):
    torch.set_num_threads(4);set_num_threads(opt.threads)
    for who in ([opt.who] if opt.who else PAIR):
        a=ready(who,opt.tag)
        m,w,labels=bank(a,opt.movie)
        chosen=np.arange(0,len(m),opt.skip)
        for group in opt.groups:
            for side in (['']if group in ('Pelvis','Collar')else SIDES):
                part=side+group
                file=W/'metrics'/f'{who}-{opt.tag}-{opt.movie}-{part}-depth{opt.skip}.json'
                if file.exists() and not opt.again:continue
                t=time.monotonic()
                rows=identify(a,group,side,m,w,chosen)
                for k,h in rows.items():h['label']=labels[k]
                file.write_text(json.dumps(rows))
                print(who,part,'poses',len(rows),'of',len(chosen),'short',sum(r['span']<108 for r in rows.values()),
                      'depth',np.round(np.percentile([v['depth']for v in rows.values()]or[0],[50,80,98,100]),1),'seconds',round(time.monotonic()-t,1),flush=True)
        del a,m,w

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--movie',default='palm2')
    p.add_argument('--groups',nargs='+',default=['Shoulder','Pelvis','Foot','Wrist'])
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--threads',type=int,default=8)
    p.add_argument('--skip',type=int,default=5)
    p.add_argument('--again',action='store_true')
    analyze(p.parse_args())
