"""Matched views of the left big-toe root through the measured motion."""
from astraleg_denseclose import *


def source(s,who):
    p,q=s.split('/')
    return folder(p,who)/('legAstraDense'+q+'.npz')


def caption(block,text,xy,scale=.48):
    cv2.putText(block,text,xy,cv2.FONT_HERSHEY_DUPLEX,scale,(240,233,224),1,cv2.LINE_AA)


def run(a,r,opt,already=False):
    who=a.who
    if not already:
        for p in folder('Final',who).glob('*.npz'):apply_patch(a,p)
    data=dict(np.load(folder('Visible',who)/'legAstraDenseLeftVisibility.npz'))
    ids,lut,f=setup(a,'Left')
    assert np.array_equal(ids,data['ids'])
    focus=data['reverse']&(data['rows']==15101)
    pivot=np.unique(data['iv'][focus])
    axis=data['dirs'][data['visibility'][focus].sum(0).argmax()]
    scale=opt.width
    size=opt.px
    posidx=np.array(opt.rows)
    m,w=motion(a,r,np.maximum(posidx,0))
    titles=[str(j)+'    '+r.name(int(j))if j>=0 else '' for j in posidx]
    if min(posidx)<0:
        M,W,L=take_data(a,'staged34')
        for i,j in enumerate(posidx):
            if j<0:
                m[i]=M[-1-j];w[i]=W[-1-j];titles[i]='staged34   '+L[-1-j]
    base=Live(a,ids,True)
    pos,n0=local(a,m,*base.pose(m,w),'Left')
    normals=[n0]
    for trial in opt.trials:
        path=source(trial,who)
        d=np.load(path)
        assert not np.any(d['p'])
        cols=[a.names.index(name)for name in d['names']]
        ix=np.ix_(cols,d['ix'])
        old=a.morphs('NORMAL')[ix].copy()
        apply_patch(a,path)
        p,n=local(a,m,*Live(a,ids,True).pose(m,w),'Left')
        print(trial,'position mismatch mm',float(abs(p-pos).max()),flush=True)
        normals.append(n)
        a.morphs('NORMAL')[ix]=old
    nmesh=np.stack([vertex_normals(x,f)for x in pos])
    normals.append(nmesh)
    labels=opt.labels or ['Final',*[s.split('/')[1]for s in opt.trials],'Mesh normals']
    assert len(labels)==len(normals)
    ncols=len(labels)+1
    cap=np.full((40,ncols*size,3),(31,25,20),'B')
    for i,s in enumerate(['Context',*labels]):caption(cap,s,(i*size+10,26),.50)
    blocks=[cap]
    color=np.zeros(len(f),'f')
    errors=[]
    for i,(x,j)in enumerate(zip(pos,posidx)):
        mid=x[pivot].mean(0)
        face=norm(nmesh[i,pivot].mean(0))
        direction=axis if 15099<=j<=15103 else face
        if opt.medial:direction=norm(direction+np.array([-.66,.13,.25]))
        up=np.array([0.,1.,0.])if abs(direction[1])<.75 else np.array([0.,0.,1.])
        header=np.full((36,ncols*size,3),(23,19,16),'B')
        caption(header,titles[i],(11,24),.51)
        ctx=.55*mid+.45*x[abs(x[:,2]-mid[2])<72.].mean(0)
        images=[render(x,n0[i],f,color,ctx,direction,up,183.,size,aa=opt.aa)]
        images.extend(render(x,n[i],f,color,mid,direction,up,scale,size,aa=opt.aa)for n in normals)
        reference=images[-1].astype(float)
        def compare(image):
            diff=image.astype(float)-reference
            return dict(meanAbsolute=round(float(abs(diff).mean()),4),
                        rmse=round(float((diff**2).mean()**.5),4),
                        p95=round(float(np.percentile(abs(diff),95.)),4))
        errors.append(dict(frame=int(j),title=titles[i],widthMm=scale,
                           errors={label:compare(img)for label,img in zip(labels[:-1],images[1:-1])}))
        blocks.extend([header,np.hstack(images)])
    path=folder(opt.out,who)/('legAstraDense'+opt.name+'.png')
    assert cv2.imwrite(str(path),np.vstack(blocks))
    path.with_suffix('.json').write_text(json.dumps(errors,indent=2))
    print(path)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('trials',nargs='+')
    p.add_argument('--out',default='NormalB')
    p.add_argument('--name',default='Compare')
    p.add_argument('--px',type=int,default=238)
    p.add_argument('--aa',type=int,default=1)
    p.add_argument('--width',type=float,default=49.)
    p.add_argument('--rows',type=int,nargs='+',default=[15101,15102,15107,17451,18091])
    p.add_argument('--labels',nargs='+')
    p.add_argument('--medial',action='store_true')
    opt=p.parse_args()
    a,r=asset('mr-color')
    run(a,r,opt)
