"""Fit a limited normal response to the changed local surface.
Preserve the authored neutral shading and every recorded grip.
"""
from astraskin_digit_source import *

@njit(cache=True,parallel=True)
def geometric(q,f):
    out=np.zeros_like(q)
    for h in prange(len(q)):
        for r in range(len(f)):
            i,j,k=f[r,0],f[r,1],f[r,2]
            x=q[h]
            a=x[j,0]-x[i,0];b=x[j,1]-x[i,1];c=x[j,2]-x[i,2]
            d=x[k,0]-x[i,0];e=x[k,1]-x[i,1];g=x[k,2]-x[i,2]
            u=b*g-c*e;v=c*d-a*g;w=a*e-b*d
            for t in (i,j,k):
                out[h,t,0]+=u;out[h,t,1]+=v;out[h,t,2]+=w
    return out

def pad(p,edit):
    h=neighbors(p.n,p.f,edit.ids,2)
    ids=np.flatnonzero(h<=2)
    index=np.full(p.n,-1,np.int32);index[ids]=np.arange(len(ids))
    d=np.zeros((len(p.names),len(ids),3))
    d[:,index[edit.ids]]=edit.d
    return SimpleNamespace(ids=ids,index=index,d=d,f=localgraph(ids,p.n,p.f),keep=h[ids]<=1,blk=Poses(p,ids))

def rows_for_shading(p,edit):
    tr=travel(p,edit.d)
    dense=tr[:p.dense]
    n=p.dense
    return np.unique(np.r_[p.risk,np.arange(n, len(tr),13),np.arange(0,n,103),
                            np.argsort(-dense)[:98],np.argsort(-dense)[98:3600:19]])

def shade(p,edit,strength=.65,limit=.092,unit=.18,hold=450.,ridge=.002):
    s=pad(p,edit)
    rows=rows_for_shading(p,edit)
    fit=[]
    for i in range(0,len(rows),80):
        sel=rows[i:i+80]
        q,n,R=s.blk.transform(sel)
        dx=(p.F[sel]@s.d.reshape(len(s.d),-1)).reshape(q.shape)
        moved=q.astype(float)+np.einsum('fvij,fvj->fvi',R,dx)
        before=geometric(q.astype(float),s.f)[:,s.keep]
        after=geometric(moved,s.f)[:,s.keep]
        R=R[:,s.keep].astype(float)
        Rt=R.swapaxes(-2,-1)
        inverse=np.linalg.solve(Rt@R+.003*np.eye(3),Rt)
        a=norm(np.einsum('fvij,fvj->fvi',inverse,before))
        b=norm(np.einsum('fvij,fvj->fvi',inverse,after))
        target=b-a
        # Slivers on the old, folded side can flip completely. They must
        # not force a discontinuity in the stored custom shading.
        target*=np.minimum(1.,.28/np.maximum(1.e-8,length(target)))[...,None]
        fit.append(target)
    target=np.concatenate(fit)
    F=p.F[rows]
    allw=p.F[:p.dense]
    grip=p.F[p.dense:]
    cov=F.T@F/len(F)+hold*(grip.T@grip)/len(grip)+.08*(allw.T@allw)/len(allw)
    sol=np.linalg.solve(cov+ridge*np.eye(len(F.T)),F.T/len(F))
    dn=(sol@target.reshape(len(F),-1)).reshape((len(s.d),-1,3))*strength
    # Limit each authored response independently and simultaneous response
    # over all inputs. Retain the small gradient just beyond the moved ring.
    power=np.zeros(dn.shape[1])
    for j in range(0,len(allw),360):
        v=(allw[j:j+360]@dn.reshape(len(dn),-1)).reshape(-1,len(power),3)
        power=np.maximum(power,np.sqrt(dot(v,v).max(0)))
    key=length(dn).max(0)
    factor=np.maximum(1.,np.maximum(power/limit,key/unit))
    dn/=factor[None,:,None]
    approx=(F@dn.reshape(len(F.T),-1)).reshape(target.shape)
    rms=lambda v:np.sqrt(np.mean(dot(v,v)))
    print('shade',p.name,'samples',len(rows),'vertices',len(s.ids),'target',round(float(length(target).max()),4),
          'rms',round(float(rms(target)),6),round(float(rms(approx-target)),6),
          'max power',round(float(np.max(power/factor)),5),'max key',round(float(length(dn).max()),4),flush=True)
    assert rms(approx-target)<rms(target)
    return SimpleNamespace(ids=s.ids[s.keep],d=s.d[:,s.keep],dn=dn)

def output(p,edit,label):
    target=W/label/p.actor/(label+'-'+p.side+'Digits.npz')
    target.parent.mkdir(exist_ok=True,parents=True)
    assert not target.exists()
    assert np.all(np.isfinite(edit.d)) and np.all(np.isfinite(edit.dn))
    ix=edit.ids
    np.savez_compressed(target,ix=p.ids[ix],rawIndex=p.raw[ix],names=p.names,
                        p=(edit.d*.001).astype('f'),n=edit.dn.astype('f'))
    return packed(p,label)

def summary(p,edit,label):
    tr=travel(p,edit.d)
    normtr=travel(p,edit.dn)
    split=p.dense+p.staged
    info={}
    for tag,sel in [('set150',slice(0,p.dense)),('staged34',slice(p.dense,split)),('fashion148',slice(split,None))]:
        info[tag]=dict(motionMm=np.percentile(tr[sel],[50,95,99,99.9,100]),chord=np.percentile(normtr[sel],[50,95,99,99.9,100]))
    info['indices']=dict(peak=int(np.argmax(tr)),normal=int(np.argmax(normtr)))
    info['driverMm']=length(edit.d).max()
    info['driverNormal']=length(edit.dn).max()
    info['count']=len(edit.ids)
    report(f'{p.name}-{label}-travel',info)
    np.savez(OUT/f'{p.name}-{label}-drift.npz',motion=tr,normals=normtr)
    print('travel',p.name,label,'dmm',np.round([tr.max(),tr[p.dense:split].max(),tr[split:].max()],6),
          'chord',np.round([normtr.max(),normtr[p.dense:split].max(),normtr[split:].max()],6),flush=True)

def stage(p,base,extra,label,options):
    edit=combined(p,base,extra)
    z=marked(p)
    shadefit=shade(z,edit,**options)
    asset=output(p,shadefit,label)
    summary(p,asset,label)
    return asset

if __name__=='__main__':
    parser=select_arguments()
    parser.add_argument('label')
    parser.add_argument('--mr',default='test5')
    parser.add_argument('--ms',default='test4')
    parser.add_argument('--extra',default='extra1')
    parser.add_argument('--settings',default='{}')
    args=parser.parse_args()
    assert args.label.startswith('skinAstraDigit')
    for actor in args.who:
        for side in args.sides:
            p=read(actor,side)
            base=args.mr if actor==PAIR[0]else args.ms
            stage(p,base,args.extra,args.label,json.loads(args.settings))
            del p
            gc.collect()
