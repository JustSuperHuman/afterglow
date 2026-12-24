"""Show the authored moving surface with a matched camera across two stacks."""
from astraleg_densefield import *
from clay import render


def lenses(a,r,group,side,frame,m,v,pivot,focus):
    leg=m[a.idx[side+'Leg'],:3,:3]
    if group=='Foot':
        foot=m[a.idx[side+'Foot'],:3,:3]
        x,y,z=foot.T
        outward=1. if side=='Left'else -1.
        ankle=frame in (61046,61047,61048,61049,15858)
        if ankle:
            m0=norm(leg[:,1]+y)
            ax=norm(np.cross(m0,z))
            # Keep the crop at the top of the calf out of the ankle view.
            view=norm(.61*m0+z-.38*outward*ax)
            view=norm(view-leg[:,1]*max(0.,view@leg[:,1]-.28))
            if view@leg[:,1]>.66:view=norm(.76*z-.82*outward*x)
            return [(pivot,-outward*ax+.27*m0+.29*z,m0,.319),
                    (focus,outward*ax+.32*m0+.2*z,m0,.247),
                    (focus,view,m0,.195)]
        return [(pivot,-outward*x+.07*y+.02*z,y,.29),
                (focus,-outward*x+.35*y+.17*z,y,.134),
                (focus,-outward*x*.12+y-.20*z,z,.134)]
    thigh=m[a.idx[side+'UpLeg'],:3,:3]
    up=norm(thigh[:,1]+leg[:,1])
    ax=norm(np.cross(thigh[:,1],-leg[:,1]))
    back=norm(thigh[:,1]-leg[:,1])
    return [(pivot,ax,up,.436),(focus,-ax+.16*back,up,.323),(focus,.73*back+.9*ax,up,.254)]


def shoot(a,r,t,group,side,rows,options,ref=None):
    R,iv,span=groups(t,side,group)
    extras=getattr(options,'additional',{}).get((group,side),())
    rows=[q for q in rows if q in R or q in extras]
    if not rows:return [],{}
    m,w=motion(a,r,rows)
    sign=1. if side=='Left' else -1.
    flag=(a.p[:,0]*sign>0.)&(a.first<a.offsets[5])
    flag&=(a.p[:,1]<.357)if group=='Foot'else (a.p[:,1]<a.knee+.372)
    ids=np.flatnonzero(flag)
    lut,f=graph(a,ids)
    s=Skin(a,ids)
    pts,shade=map(to_np,s.evaluate(m,w))
    fc={}
    out=[]
    for j,q in enumerate(rows):
        if q in R:
            verts=lut[a.welded[np.unique(iv[R==q])]]
        else:
            d=np.load(folder(options.patch,a.who)/('legAstraDense'+side+group+'.npz'))
            coeff=w[j,[a.names.index(k)for k in d['names']]]
            energy=np.linalg.norm(np.einsum('k,kvc->vc',coeff,d['p']),axis=1)
            verts=lut[d['ix'][energy>energy.max()*.74]]
        assert min(verts)>=0
        if ref is not None:
            cam=ref[q]
        else:
            focus=np.mean(pts[j,verts],axis=0)
            p=a.p[ids]
            if group=='Foot':
                core=(p[:,2]>a.head(side+'ToeBase')[2]-.093)&(p[:,1]<.060)
            else:
                core=abs(p[:,1]-a.knee)<.084
            pivot=(pts[j,core].max(0)+pts[j,core].min(0))*.5
            cam=lenses(a,r,group,side,q,m[j],pts[j],pivot,focus)
        fc[q]=cam
        error=np.zeros(len(f),'f')
        if options.mark:
            error[np.isin(f,verts).any(1)]=.38
        images=[]
        for i,camera in enumerate(cam):
            images.append(render(pts[j],shade[j],f,error if i else error*0.,*camera,options.px,aa=options.aa))
        out.append((side+' '+group+'    /    '+str(q)+'    '+r.name(q),np.hstack(images)))
    return out,fc


def run(a,r,opt):
    rows=opt.rows or [17451,18430,15101,18237,18071,61046,61048,52112,36061,61024]
    t=table(a.who)
    source={}
    before=[]
    after=[]
    for group in opt.group:
        for side in opt.side:
            images,ref=shoot(a,r,t,group,side,rows,opt)
            source[(group,side)]=ref
            before.extend(images)
    if opt.patch:
        for file in sorted(folder(opt.patch,a.who).glob('*.npz')):
            if file.stem.endswith(('Foot','Knee')):apply_patch(a,file)
        for group in opt.group:
            for side in opt.side:
                images,_=shoot(a,r,t,group,side,rows,opt,source[(group,side)])
                after.extend(images)
    out=folder(opt.out,a.who)
    batch=2 if after else 4
    for start in range(0,len(before),batch):
        strips=[]
        for j,(title,image)in enumerate(before[start:start+batch],start):
            for label,img in ([('Before',image),('After',after[j][1])]if after else [('Original',image)]):
                pad=np.full((34,image.shape[1],3),(26,23,22),'B')
                cv2.putText(pad,a.who+'   /   '+title+'    /    '+label,(15,24),
                    cv2.FONT_HERSHEY_DUPLEX,.56,(231,226,214),1,cv2.LINE_AA)
                strips.extend((pad,img))
        file=out/('legAstraDenseViews'+str(start//batch)+'.png')
        assert cv2.imwrite(str(file),np.vstack(strips))
        print(file,flush=True)


if __name__=='__main__':
    p=parse()
    p.add_argument('--out',default='Inspect')
    p.add_argument('--mark',action='store_true')
    p.add_argument('--patch')
    p.add_argument('--px',type=int,default=348)
    p.add_argument('--aa',type=int,default=1)
    p.add_argument('--rows',nargs='+',type=int)
    opt=p.parse_args()
    for who in opt.who:
        a,r=asset(who)
        run(a,r,opt)
        del a,r
        gc.collect()
