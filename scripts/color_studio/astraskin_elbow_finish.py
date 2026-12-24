"""Produce additive elbow corrections and quantify forearm and hinge drift."""
from astraskin_elbow_health import *
from astraskin_digit_finish import shade
from astraskin_elbow_views import sheet,panel,frame

def output(p,edit,label):
    target=W/label/p.actor/(label+'-'+p.side+'Elbow.npz')
    target.parent.mkdir(exist_ok=True,parents=True)
    assert not target.exists()
    assert np.isfinite(edit.d).all()and np.isfinite(edit.dn).all()
    keep=(np.max(abs(edit.d),axis=(0,2))>1.e-7)|(np.max(abs(edit.dn),axis=(0,2))>2.e-7)
    loc=edit.ids[keep]
    np.savez_compressed(target,ix=p.ids[loc],rawIndex=p.raw[loc],names=p.names,
                        p=(edit.d[:,keep]*.001).astype('f'),n=edit.dn[:,keep].astype('f'))
    return from_patch(p,label)

def paired_motion(p,edit,rows):
    fix=np.zeros((len(p.names),len(p.b),3))
    fix[:,edit.ids]=edit.d
    support=np.flatnonzero(np.max(abs(fix),axis=(0,2))>0.)
    ids=edit.ids
    t=SimpleNamespace(ids=ids,index=np.full(p.n,-1,int));t.index[ids]=np.arange(len(ids))
    original=Poses(p,t.ids);patch=posed_block(p,t,edit)
    dp=[];dn=[];centers=[];distal=[];proximal=[]
    fore=(p.offset[:,0]>31.)&(p.offset[:,0]<122.)
    upper=(p.offset[:,0]<-31.)&(p.offset[:,0]>-122.)
    for start in range(0,len(rows),125):
        sel=rows[start:start+125]
        q,n,_=original.transform(sel,fast=True)
        x,b,_=patch.transform(sel,fast=True)
        delta=x-q
        dp.append(length(delta).max(1))
        dn.append(length(n-b).max(1))
        distal.append(length(delta[:,fore[ids]].sum(1))/fore.sum())
        proximal.append(length(delta[:,upper[ids]].sum(1))/upper.sum())
        centers.append(length(delta.sum(1))/p.n)
    return np.stack([np.concatenate(lst)for lst in (dp,dn,distal,proximal,centers)],1)

def check_motion(p,edit,label):
    source=np.load(OUT/f'{p.name}-base-limb.npz')['stats'][:,0]
    drift=travel(p,edit.d)
    dense=drift[:p.dense]
    near=np.unique(np.r_[p.risk,np.flatnonzero(source[:p.dense,0]<.045),np.argsort(-dense)[:90],
                         np.linspace(0,p.dense-1,158,dtype=int)])
    near=near[~handoff(p,near)]
    rows=np.r_[near,p.film[:p.staged],p.axis]
    values=paired_motion(p,edit,rows)
    data={}
    for key,sel in [('denseRisk',rows<p.dense),('staged34',(rows>=p.dense)&(rows<p.hinge)),
                    ('hinge',rows>=p.hinge),('hingeDeep',rows>=p.hinge+151)]:
        if key=='hingeDeep':sel&=rows<p.hinge+159
        subset=values[sel]
        loc=rows[sel]
        maxrow=int(loc[subset[:,0].argmax()])
        data[key]=dict(poses=len(loc),maxRow=maxrow,worst=source_name(p,maxrow),maxMm=subset[:,0].max(),
                       normalChord=subset[:,1].max(),angleDeg=np.rad2deg(2.*np.arcsin(subset[:,1].max()*.5)),
                       forearmCenterMm=subset[:,2].max(),armCenterMm=subset[:,3].max(),meanPositionMm=subset[:,4].max())
        print(p.name,label,key,len(loc),'max mm/chord/centers',subset.max(0).round(5),'peak',source_name(p,maxrow),flush=True)
    x=p.offset[edit.ids]
    data.update(controlCount=len(p.names),vertices=len(edit.ids),moved=int(np.any(edit.d,axis=(0,2)).sum()),
                offsetMin=x.min(0),offsetMax=x.max(0),maxKeyMm=length(edit.d).max(),keyNormal=length(edit.dn).max(),
                maxPreskinMm=dense.max(),medianPreskinMm=np.median(dense),controllerNames=p.names.tolist(),
                sha=hashlib.sha256(edit.source.read_bytes()).hexdigest(),inputs=list(map(str,p.source)))
    report(f'{p.name}-{label}-motion',data)
    np.savez(OUT/f'{p.name}-{label}-motion.npz',rows=rows,values=values,drift=drift)
    return data

def prepare(p,label,initial,options):
    base=prior_data(p,initial)
    fix=shade(p,base,**options)
    asset=output(p,fix,label)
    check_motion(p,asset,label)
    return asset

def detail(p,edit,label,px=256):
    if p.side=='Left':
        cases=[(47762,[1.,.07,-.38],72.),(16412,[.91,.1,.68],74.),(53618,[-.95,.08,-.25],125.),
               (p.dense+1246,[-.95,.08,-.25],145.),(p.hinge+45,[.84,.07,.70],138.),(p.hinge+158,[-1.,.05,-.16],208.)]
    else:
        cases=[(10351,[1.,.06,-.34],72.),(65342,[.91,.13,.75],76.),(32401,[.91,.15,-.38],144.),
               (p.dense+1240,[-.94,.14,-.25],145.),(p.hinge+45,[.84,.07,.70],138.),(p.hinge+158,[1.,.04,-.2],208.)]
    rows=np.asarray([r for r,_,_ in cases])
    q,n=frame(p,rows);v,b=frame(p,rows,edit)
    out=[]
    for j,(row,axis,width)in enumerate(cases):
        sel=(p.rows==row)
        if sel.any():center=q[j,np.unique(p.iv[sel])].mean(0)
        elif j in (1,3,4):
            ref=np.array([10.,-52.,-33.])if j!=3 else np.array([0.,21.,44.])
            center=q[j,int(np.argmin(length(p.offset-ref)))]
        else:center=np.array([0.,0.,-24.])
        key=(str(row)if row<p.dense else source_name(p,row).split('/',1)[1])+'  '+str(round(p.theta[row],1))
        items=[panel(p,key,q[j],n[j],np.asarray(axis),278.,px,marked=False)]
        for text,point,normal in [('Source',q[j],n[j]),('Revised',v[j],b[j])]:
            items.append(panel(p,text+'   '+str(int(width))+' mm',point,normal,np.asarray(axis),width,px,center))
        out.append(np.hstack(items))
    dest=OUT/f'{p.name}-{label}-detail.png'
    cv2.imwrite(str(dest),np.vstack(out))
    print(dest,flush=True)
if __name__=='__main__':
    parser=select_arguments()
    parser.add_argument('label')
    parser.add_argument('--initial',default='fit6')
    parser.add_argument('--keys',default='pure')
    parser.add_argument('--settings',default='{"strength":0.67,"limit":0.11,"unit":0.19,"hold":0.4,"ridge":0.0015}')
    parser.add_argument('--view',action='store_true')
    parser.add_argument('--existing',action='store_true')
    args=parser.parse_args()
    assert args.label.startswith('skinAstraElbow')
    for side in args.sides:
        p=locations(read(PAIR[0],side,keys=args.keys))
        edit=from_patch(p,args.label) if args.existing else prepare(p,args.label,args.initial,json.loads(args.settings))
        if args.view:detail(p,edit,args.label)
        del p
        gc.collect()
