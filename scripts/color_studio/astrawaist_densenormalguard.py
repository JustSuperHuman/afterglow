"""Bound directional changes of custom normals across captured and holdout motion."""
from astrawaist_denseverify import *
from smooth_light import face_normal

torch.set_num_threads(2)
set_num_threads(2)


def protect(a,t,r,o):
    p=measure_patch(a,t,0.,False)
    s=Skin(a,p.ix)
    loc=indices(p.lut[t.ix])
    f=indices(p.full)
    source=s.fields[1].reshape(len(a.names),p.n,3)[:,loc].flatten(1)
    active=torch.nonzero((source!=0.).any(1)).flatten()
    source=source[active].contiguous()
    geometry=s.fields[0].reshape(len(a.names),p.n,3).clone()
    geometry[np.ix_(t.cols,p.lut[t.ix])]+=tensor(t.p)
    pk=torch.nonzero((geometry!=0.).any((1,2))).flatten()
    pf=geometry[pk].flatten(1).contiguous()
    normal=tensor(t.n).flatten(1)
    limits=torch.ones(len(t.ix))
    # Include all known changing contacts and strong outliers between the
    # selected high-rate poses, in addition to the complete old stress bank.
    facts=archive(path(a.who,o.watch,'library-new.npz'))
    rows=facts['which']
    if o.stride:rows=np.union1d(rows,np.arange(0,r.steps[-1],o.stride))
    bank,coefs,labels=battery(a)
    start=time.monotonic()
    base_cot=1./np.tan(np.deg2rad(o.angle))
    relief_cot=1./np.tan(np.deg2rad(min(o.angle+17.,74.)))
    for tag,idx in [('library',rows),('stress',np.arange(len(bank)))]:
        affected=0;essential=0;before=-1.;after=-1.;hot=None
        for k in range(0,len(idx),56):
            sel=idx[k:k+56]
            if tag=='library':m,c=read(a,r,sel)
            else:m,c=bank[sel],coefs[sel]
            maps=dual_skin(tensor(m[:,:,:3,:]),tensor(quat(m[:,:,:3,:3])),s.j,s.w,s.d)
            R=maps[:,loc,:,:3]
            U=tensor(c)
            original=s.n[loc]+(U[:,active]@source).reshape(len(m),-1,3)
            change=(U[:,t.cols]@normal).reshape(len(m),-1,3)
            V=mul3(R,original)
            D=mul3(R,change)
            length=V.norm(dim=-1).clamp_min(1.e-6)
            axis=V/length[...,None]
            along=dot(axis,D)
            tangent=(D-axis*along[...,None]).norm(dim=2)
            current=dot(axis,unit(V+D)).clamp(-1.,1.)
            trouble=(current<.72)|((length+along)<.47*length)
            ratio=tangent*base_cot-along
            factor=torch.maximum(ratio,-along/.56)
            affected+=int(trouble.sum())
            if torch.any(trouble):
                indices0=torch.where(trouble.any(1))[0]
                raw=s.p+(U[indices0][:,pk]@pf).reshape(len(indices0),-1,3)
                Q=mul3(maps[indices0,:,:,:3],raw)+maps[indices0,:,:,3]
                target=face_normal(Q*1000.,f)[:,loc]
                first=dot(axis[indices0],target)
                last=dot(unit((V+D)[indices0]),target)
                good=(first<.40)&(last>.61)&trouble[indices0]
                essential+=int(good.sum())
                projected=tangent[indices0]*relief_cot-along[indices0]
                factor[indices0]=torch.where(good,torch.maximum(projected,-along[indices0]/.73),factor[indices0])
            # A hard analytic angular cone in each deformed tangent frame.
            candidate=torch.clamp(.99*length/factor.clamp_min(1.e-7),max=1.)
            limits=torch.minimum(limits,candidate.min(0).values)
            old_peak=float(torch.rad2deg(torch.acos(current.min())))
            if old_peak>before:
                before=old_peak
                where=int(current.argmin().item())
                v=where%len(t.ix)
                hot=(int(sel[where//len(t.ix)]),int(t.ix[v]),a.p[t.ix[v]].round(4).tolist())
            cosine=dot(axis,unit(V+D*limits[None,:,None])).clamp(-1.,1.)
            after=max(after,float(torch.rad2deg(torch.acos(cosine.min()))))
        print(tag,'normal peak before/after guard',round(before,2),round(after,2),'at',hot,
              'atypical samples',affected,'improved by actual curvature',essential,flush=True)
    scale=to_np(limits)
    print('normal guard',int((scale<1.).sum()),'vertices affected, minimum',round(float(scale.min()),4),
          'sec',round(time.monotonic()-start,2),flush=True)
    return t.n*scale[None,:,None]
