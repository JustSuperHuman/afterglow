"""Technical views of the collision seams in body and world space."""
from legAstraReachPilot import *
from types import SimpleNamespace as NS


def intersections(tri):
    # Winding does not matter here. Intersect each supplied edge with the
    # plane of its paired triangle. The scan has already tested containment.
    p,q,a,b,c=tri.astype(float).transpose(1,0,2)
    n=np.cross(b-a,c-a)
    dot=lambda s,t:(s*t).sum(1)
    denom=dot(q-p,n)
    t=dot(a-p,n)/denom
    assert np.all((-1.e-2<=t)&(t<=1.01)),(t.min(),t.max())
    return p+t[:,None]*(q-p)


def markers(a,d,ids,lut,frame,x,f,labels,sign):
    mask=d['rows']==frame
    if not mask.any():return np.zeros(len(f),'f'),{}
    raw=a.welded[d['iv'][mask]]
    Q=lut[raw]
    assert np.min(Q)>=0
    hot=np.unique(Q)
    upper=hot[labels[hot]=='trunk']
    border=intersections(x[Q])
    bind=1000.*a.p[ids]
    # Dimensions of the seam in its principal directions, not depth.
    v=border-border.mean(0)
    R=np.linalg.svd(v,full_matrices=False)[2].T
    size=np.ptp(v@R,axis=0)
    tags=dict(bounds=size.astype(float).round(2).tolist(),
              materialMm=round(float(d['span'][mask].max()),2),count=int(len(Q)),
              trunkAboveHipMm=np.round([bind[upper,1].min()-a.hy*1.e3,bind[upper,1].max()-a.hy*1.e3],1).tolist()if len(upper)else [])
    color=np.zeros(len(f),'f')
    color[np.isin(f,hot).any(1)]=.84
    return color,tags


def caption(image,label,x=12,y=25,size=.50):
    cv2.putText(image,label,(x,y),cv2.FONT_HERSHEY_DUPLEX,size,(238,232,227),1,cv2.LINE_AA)


def pages(a,r,d,opt,method=None):
    output=path(opt.out,a.who)
    keep=(a.first<a.offsets[4])
    ids=np.flatnonzero(keep)
    lut,f=graph(a,ids)
    names,group=classify(a,ids)
    tag=names[group]
    close=f[(abs(a.p[ids[f],0])<.271).all(1)]
    rows=np.array(opt.rows)
    m,w=motion(a,r,rows)
    data={s:anchors(a,m,s)for s in SIDES}
    size=opt.size
    title=np.full((42,4*size,3),(29,23,19),'B')
    labels=['Pose','Profile and seam','Oblique and seam','Thigh and torso']if method is None else ['Source pose','Trial pose','Source profile','Trial profile']
    for i,label in enumerate(labels):caption(title,label,i*size+11,28,.52)
    pages=[title]
    records=[]
    actor=Live(a,ids)
    for j,row in enumerate(rows):
        use=d['side'][d['rows']==row]
        if not len(use):continue
        side='Left'if np.count_nonzero(use=='L')>=np.count_nonzero(use=='R')else 'Right'
        sign=1. if side=='Left'else -1.
        fields={k:v[j]for k,v in data[side].items()}
        hip,knee,mid,clav=[fields[key]for key in ('hip','knee','mid','clav')]
        lat,up,forward=fields['basis']
        ctx=.3*mid+.23*clav+.19*knee+.14*fields['foot']+.14*fields['other']
        aim=.38*mid+.23*clav+.26*knee+.13*hip
        world=np.array([0.,1.,0.])
        profile=norm(.93*lat+.31*forward+.21*up)
        angular=norm(.51*lat+.85*forward+.26*up)
        heading=norm(forward+lat*.48)
        heading=norm(heading*np.array([1.,.18,1.]))
        src=actor.pose(m[j:j+1],w[j:j+1])[0]*1000.
        ns=vertex_normals(src,f)
        hot,stats=markers(a,d,ids,lut,row,src,close,tag,sign)
        records.append(dict(row=int(row),side=side,label=r.name(int(row)),**stats))
        print(a.who,row,r.name(int(row)),side,stats,flush=True)
        def tile(x,n,cam,center,width,edges=f,vertical=world,flag=None):
            colors=np.zeros(len(edges),'f')if flag is None else flag
            return render(x,n,edges,colors,center,cam,vertical,width,size,aa=opt.aa)
        axis=norm(np.cross(world,heading))
        project=src@np.stack([axis,world],axis=1)
        width=max(1100.,float(np.ptp(project,axis=0).max())*1.08)
        screen=.5*(project.min(0)+project.max(0))
        ctx=axis*screen[0]+world*screen[1]+heading*(heading@mid)
        panel=[tile(src,ns,heading,ctx,width)]
        if method is None:
            panel.extend([tile(src,ns,profile,aim,790.,close,up,hot),
                tile(src,ns,angular,aim,790.,close,up,hot),
                tile(src,ns,profile,aim,790.,close,up,np.where(tag[close[:,0]]=='trunk',.49,-.53))])
        else:
            y,u,phi=method(a,m[j:j+1],w[j:j+1],side)
            dst=actor.pose(y,u)[0]*1000.
            nd=vertex_normals(dst,f)
            panel.extend([tile(dst,nd,heading,ctx,width),
              tile(src,ns,profile,aim,790.,close,up,hot),tile(dst,nd,profile,aim,790.,close,up)])
            records[-1]['angle']=float(phi[0])
        head=np.full((37,4*size,3),(27,22,17),'B')
        line=f"{a.who}    {row}    {r.name(int(row))}    {side}    {stats['count']} crossings"
        if method is not None:line+=f"    {float(phi[0]):.2f} deg"
        caption(head,line)
        pages.extend([head,np.hstack(panel)])
    assert cv2.imwrite(str(output/('legAstraReach'+opt.name+'.png')),np.vstack(pages))
    (output/('legAstraReach'+opt.name+'.json')).write_text(json.dumps(records,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--who',nargs='+',choices=list(TAG),default=list(TAG))
    p.add_argument('--out',default='Survey')
    p.add_argument('--name',default='Contact')
    p.add_argument('--size',type=int,default=222)
    p.add_argument('--aa',type=int,default=1)
    p.add_argument('--rows',nargs='+',type=int,default=[2850,18900,24889,61024,61054,62522,62549])
    opt=p.parse_args()
    for who in opt.who:
        a=ready(who,SOURCE)
        r=Reader(a,BANK);d=read(who)
        pages(a,r,d,opt)
        del a,r,d
        gc.collect()
