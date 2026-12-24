"""Joint proof of the two independent front and rear cervical layers."""
from astraskin_dense_fine import *
from attachments import Attachment

def authored(a,ids,m,w):
    skin=Live(a,ids,normals=True)
    V,N=[],[]
    for j in range(0,len(m),4):
        q,n=skin.pose(m[j:j+4],w[j:j+4])
        V.append(q);N.append(n)
    return np.concatenate(V),np.concatenate(N)
def study(a,opt):
    reader=Reader(a,'set100')
    p=bands(front(a))
    rows=cases('chest')
    m=a.canonical(reader.matrices(rows),'Spine2')
    w=coefficients(a,m,2)
    before=authored(a,p.ids,m,w)
    before_views=None
    if opt.photo:before_views=surfaces(a,opt)
    layers=apply_both(a,opt.name)
    after=authored(a,p.ids,m,w)
    result={'files':{key:dict(file=str(k.file.relative_to(W)),sha=k.sha)for key,k in layers.items()}}
    affected=np.isin(p.ids,layers['throat'].ix)
    assert affected.sum()==len(layers['throat'].ix)
    target=(p.b[:,1]>1558.)&(p.b[:,2]>95.)
    # Position, skin and expression records remain unchanged on the jaw.
    result['jawDisplacementMm']=float(length(after[0][:,target]-before[0][:,target]).max()*1e3)
    surf=Surface(p.b,p.faces)
    filter_faces=affected[p.faces].any(1)
    f=p.faces[filter_faces]
    v=p.b[f]
    b=length(np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]))
    f=f[b>.072]
    b=b[b>.072].astype('f')
    print('front',len(p.ids),len(f),'moving',affected.sum(),'peak jaw travel',result['jawDisplacementMm'],flush=True)
    focus=np.flatnonzero(np.isin(rows,[14915,15756,15786,15812,16065,18997,24797,27072,33270,33722,57118,57119,57120]))
    for name,(Q,N) in [('prior',before),('combined',after)]:
        q=Q*1e3
        count=surf.count(q)
        h=signed(q,N,f,b)
        deg=np.degrees(np.arccos(h[:,1].clip(-1.,1.)))
        g=np.minimum(nearest(p,q[focus],True)[2].min(1),nearest(p,q[focus],False)[2].min(1))
        item=dict(rows=len(rows),intersections=int(count.sum()),hits=int((count>0).sum()),
                  minSignedArea=float(h[:,0].min()),reversals=int(h[:,4].sum()),peakNormalErrorDeg=float(deg.max()),
                  clearanceMm={int(i):round(float(v),4) for i,v in zip(rows[focus],g)})
        print(name,item,flush=True)
        result[name]=item
    if opt.photo:write_views(a,opt,before_views,surfaces(a,opt))
    if opt.film:
        labels,M,U=motions(a,['staged34'])
        live=Active(a,p.ids)
        areas=[];hits=[]
        for j in range(0,len(M),60):
            current=a.canonical(M[j:j+60],'Spine2')
            q,n=live.run(current,U[j:j+60])
            areas.append(signed(q,norm(n),f,b))
            hits.append(surf.count(q))
        h=np.concatenate(areas);count=np.concatenate(hits)
        result['staged']=dict(rows=len(h),minSignedArea=float(h[:,0].min()),reversals=int(h[:,4].sum()),hits=int((count>0).sum()),
                              maxAngle=float(np.degrees(np.arccos(h[:,1].min().clip(-1.,1.)))))
        print('staged',result['staged'],flush=True)
    return result
def surfaces(a,opt):
    r=Reader(a,'set100')
    rows=np.array(opt.rows)
    m=a.canonical(r.matrices(rows),'Spine2')
    w=coefficients(a,m,2)
    x,y,z=a.p.T
    # Remove raised limbs for diagnostics only, keeping the full facial mesh.
    ids=np.flatnonzero((abs(x)<.263)&(y>1.216)&((a.first<a.offsets[2])|(a.first>=a.offsets[5])))
    bodyf=mapped_faces(a,ids)
    q,n=authored(a,ids,m,w)
    eyes=Attachment(a,['Eye','Headband'])
    eye=eyes.evaluate(m)
    eh=np.array([vertex_normals(v,eyes.f)for v in eye])
    f=np.concatenate([bodyf,eyes.f+len(ids)]).astype(np.int32)
    return SimpleNamespace(q=np.concatenate([q,eye],axis=1),n=np.concatenate([n,eh],axis=1),f=f,m=m,rows=rows)
def write_views(a,opt,before,after):
    lines=[]
    boxes=[]
    assert np.array_equal(before.f,after.f)
    for i,row in enumerate(before.rows):
        yaws=[-79,-34,45] if row!=27072 else [76,34,-50]
        x=position(before.m[i],a.jp)
        center=x[a.idx['Neck']]*.46+x[a.idx['Head']]*.54+np.array([-.014,-.029,.05])
        if row==15601:center=x[a.idx['Neck']]+np.array([0.,.027,-.043]);yaws=[-105,125,174]
        px=313
        for state,mesh in [('Source',before),('Result',after)]:
            frames=[]
            for deg in yaws:
                t=np.radians(deg)
                mid=center.copy()
                view=render(mesh.q[i],mesh.n[i],mesh.f,np.zeros(len(mesh.f)),mid,np.array([np.sin(t),-.16,np.cos(t)]),np.array([0.,1.,0.]),.30,px,1)
                box=np.full((px+24,px,3),[38,33,29],np.uint8)
                box[24:]=view
                cv2.putText(box,f'{state}   /   {row}   /   {deg}',(10,17),cv2.FONT_HERSHEY_DUPLEX,.43,
                            (231,233,233) if state=='Source' else (134,205,253),1,cv2.LINE_AA)
                frames.append(box)
            lines.append(np.hstack(frames))
        if len(lines)==6 or i==len(before.rows)-1:
            boxes.append(np.vstack(lines));lines=[]
    for i,q in enumerate(boxes):
        fn=OUT/f'{opt.name}-{opt.tag}-front{i+1}.jpg'
        assert cv2.imwrite(str(fn),q,[cv2.IMWRITE_JPEG_QUALITY,97])
        print(fn,flush=True)
if __name__=='__main__':
    u=argparse.ArgumentParser()
    u.add_argument('tag');u.add_argument('name')
    u.add_argument('--photo',action='store_true')
    u.add_argument('--film',action='store_true')
    u.add_argument('--rows',type=int,nargs='+',default=[57118,33722,15786,27072,47051,53190])
    o=u.parse_args()
    result=study(ready('mr-color',o.tag),o)
    save_summary(o.name+'-'+o.tag+'-joint',result)
