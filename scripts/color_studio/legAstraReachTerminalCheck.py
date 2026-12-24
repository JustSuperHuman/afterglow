"""Exercise, arbitrary-axis and production checks on a candidate pressure map."""
from legAstraReachTerminalField import *


def builds(a,r,opt):
    for name in opt.check:
        if name.startswith('set'):
            if name!=opt.bank:r=Reader(a,name)
            co=np.concatenate([knee_pressure(a,r.matrices(slice(j,j+1250)))for j in range(0,len(r.store),1250)])
            use=np.flatnonzero(np.max(co,axis=1)>0.)
            m,c=motion(a,r,use)
            yield name,m,c,use,len(r.store),co[use]
        elif name=='staged34':
            m,c,_=take_data(a,name)
            co=knee_pressure(a,m)
            assert co.max()==0.
            yield name,m[:0],c[:0],np.empty(0,int),len(m),co[:0]
        elif name in ['sweep38','pathTrialJ']:
            m,c,_=bank(a,name)
            co=knee_pressure(a,m)
            use=np.flatnonzero(np.max(co,axis=1)>0.)
            yield name,m[use],c[use],use,len(m),co[use]
            del m,c
            gc.collect()
        elif name in ('hinge','oblique','range'):
            if name=='hinge':
                indices=np.arange(152.,158.501,opt.step)
                m=hinges(a,indices,'Knee')
            elif name=='oblique':
                indices=np.array([[angle,pole,roll,upper,0.]for angle in (153.,154.,154.8,155.,155.3,155.8,156.,156.5,157.,157.5,158.)
                   for pole in (-27.,0.,27.)for roll in (-35.,0.,35.)for upper in (-25.,0.,25.)])
                m=stress_bends(a,indices)
            elif name=='range':
                indices=np.array([[angle,pole,roll,upper,0.]for angle in (155.,156.,157.,158.)
                    for pole in (-12.,0.,12.)for roll in (-17.,0.,17.)for upper in (-12.,0.,12.)])
                m=stress_bends(a,indices)
            m=helper_rotations(a,m,a.profile)
            c=np.stack([a.weights(m0)for m0 in m])
            yield name,m,c,indices,len(m),knee_pressure(a,m)
        else:raise ValueError(name)


def check_surface(p,v,n):
    affected=np.maximum(norm1(v),norm1(n))>0.
    mask=affected[p.f].any(1)&(p.area>.47)
    f=p.f[mask]
    am=p.area[mask]
    eMask=affected[p.edges].any(1)&(p.length>.72)
    e=p.edges[eMask]
    length=p.length[eMask]
    def metrics(q,n):
        ratios=norm1(q[:,e[:,1]]-q[:,e[:,0]])/length
        a,b,c=q[:,f].transpose(2,0,1,3)
        surf=np.cross(b-a,c-a)
        dot=diag(surf,norm(n[:,f].sum(2)))
        geo=norm1(surf)
        cs=dot/geo.clip(1.e-6)
        return (ratios>2.,ratios<.35,cs<0.,dot<.13*am,geo<.1*am,cs<.6),cs
    return metrics,e,f


def evaluate(a,p,v,h,name,rows,m,c,k,opt):
    take=np.flatnonzero(k>0.)
    if name in ('hinge','oblique','range'):take=np.arange(len(k))
    if not len(take):return None
    metrics,e,f=check_surface(p,v,h)
    before=[];after=[];diff=[];extra=[];amount=[]
    flagged=[];mins=[];ankle=[]
    for j in range(0,len(take),opt.chunk):
        sl=take[j:j+opt.chunk]
        s=posed(a,p,m[sl],c[sl])
        q,n=shifted(s,v,h,k[sl])
        q=q.astype('f')
        H,row,iv=all_hits(p,s.q)
        H1,row1,iv1=all_hits(p,q)
        def top(zone,faces):
            hot=p.y[faces]
            far=(hot.min(1)<-230.)&(hot.max(1)>200.)
            return np.bincount(zone[far],minlength=len(sl))
        ankle.append(np.column_stack([top(row,iv),top(row1,iv1)]))
        before.append(H);after.append(H1)
        z0,c0=metrics(s.q,norm(s.n))
        z1,c1=metrics(q,norm(n))
        added=np.stack([(u&~g).sum(1) for g,u in zip(z0,z1)],1)
        extra.append(added)
        diff.append(np.stack([u.sum(1)-g.sum(1) for g,u in zip(z0,z1)],1))
        for z,(g,u)in enumerate(zip(z0,z1)):
            ib,fc=np.nonzero(u&~g)
            if not len(ib):continue
            flagged.append(np.stack([sl[ib],np.full(len(ib),z),fc],1))
        mins.append(np.stack([c0.min(1),c1.min(1)],1))
        amount.append(np.stack([norm1(q-s.q).max(1),angle(np.stack([norm(s.n),norm(n)],2)).max(1)],1))
    bk,ak,d,ex,lmt,ext,leg=map(np.concatenate,[before,after,diff,extra,mins,amount,ankle])
    bad=np.concatenate(flagged)if flagged else np.empty((0,3),int)
    result=dict(test=name,probed=len(take),before=int(bk.sum()),after=int(ak.sum()),
        ankle=leg.sum(0).astype(int).tolist(),beforePoses=int(np.count_nonzero(bk)),afterPoses=int(np.count_nonzero(ak)),
        newContacts=rows[take[(bk==0)&(ak>0)]].tolist(),newStrain=ex.sum(0).astype(int).tolist(),deltaStrain=d.sum(0).astype(int).tolist(),
        peakMm=float(ext[:,0].max()),peakNormal=float(ext[:,1].max()))
    print(' ',name,len(rows),result['before'],result['after'],'far',result['ankle'],'poses',result['beforePoses'],result['afterPoses'],
       'new',len(result['newContacts']),'strain',result['newStrain'],'net',result['deltaStrain'],'peak mm',round(result['peakMm'],4),flush=True)
    if len(bad):
        for code in np.unique(bad[:,1]):
            ix=bad[bad[:,1]==code,2]
            verts=np.unique((e if code<2 else f)[ix])
            print('   new flags type',code,'unique',len(np.unique(ix)),'material mm',np.round(np.stack([p.bind[verts].min(0),p.bind[verts].max(0)]),1).tolist(),flush=True)
    if name=='hinge':
        result['maxStepMm']=float(np.abs(np.diff(ext[:,0])).max())
        result['ramp']=np.c_[rows[take],k[take],ext[:,0],bk,ak].tolist()
        print('   every fourth',np.array(result['ramp'])[::4].round(4).tolist(),flush=True)
    out=path(opt.out,p.who)
    np.savez_compressed(out/f'legAstraReach{p.leg}{name}.npz',rows=rows[take],weight=k[take],hits=np.c_[bk,ak],
             ankle=leg,add=ex,net=d,bad=bad,edge=e,face=f,ids=p.ids,extrema=ext,cos=lmt)
    return result


def report(a,r,opt):
    plans={}
    for side in opt.side:
        p=legmask(a,side)
        v,h,stats=pressure(a,p,opt)
        plans[side]=(p,v,h,dict(source=stats,tests={}))
    for name,m,c,rows,total,gate in builds(a,r,opt):
        print(a.who,name,total,len(rows),'coefficient maxima',np.max(gate,axis=0,initial=0.),flush=True)
        for side,(p,v,h,stats)in plans.items():
            k=gate[:,SIDES.index(side)]
            stats['tests'][name]=dict(total=int(total),active=int(np.count_nonzero(k)))
            res=evaluate(a,p,v,h,name,rows,m,c,k,opt)
            if res is not None:stats['tests'][name].update(res)
    for side,(p,v,h,stats)in plans.items():
        out=path(opt.out,a.who)
        (out/f'legAstraReachDetails{side}.json').write_text(json.dumps(stats,indent=2,default=float))


def check_parser():
    t=options()
    t.add_argument('--check',nargs='+',default=['set167','staged34','sweep38','pathTrialJ','hinge','oblique'])
    t.add_argument('--step',type=float,default=.125)
    t.add_argument('--chunk',type=int,default=12)
    return t


if __name__=='__main__':
    opt=check_parser().parse_args()
    for who in opt.who:
        a=model(who,opt)
        r=Reader(a,opt.bank)
        report(a,r,opt)
        del a,r
        gc.collect()
