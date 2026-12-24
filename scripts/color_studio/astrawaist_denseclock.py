"""Whole-cycle local fan audit with exact CPU skinning and edge/face tests."""
from astrawaist_denseverify import *
from numba import njit,prange
import math

torch.set_num_threads(2)
set_num_threads(2)


@njit(cache=True,parallel=True)
def inspect_all(P,N,E,F,L,A):
    out=np.zeros((len(P),16),np.float64)
    peak=np.zeros((len(P),2),np.int64)
    for k in prange(len(P)):
        q=P[k];n=N[k]
        for j in range(len(E)):
            if L[j]<=.72:continue
            u,v=E[j,0],E[j,1]
            x=q[u,0]-q[v,0]
            y=q[u,1]-q[v,1]
            z=q[u,2]-q[v,2]
            e=math.sqrt(x*x+y*y+z*z)/L[j]
            if e>2.:
                out[k,0]+=1
                if L[j]>1.5:out[k,6]+=1
            elif e<.35:
                out[k,1]+=1
                if L[j]>1.5:out[k,7]+=1
            dev=max(0.,e-1.92,.395-e)
            term=dev*dev
            out[k,12]+=term
            if term>out[k,14]:out[k,14]=term;peak[k,0]=j
        for j in range(len(F)):
            if A[j]<=.47:continue
            a,b,c=F[j,0],F[j,1],F[j,2]
            x=q[b,0]-q[a,0];y=q[b,1]-q[a,1];z=q[b,2]-q[a,2]
            u=q[c,0]-q[a,0];v=q[c,1]-q[a,1];w=q[c,2]-q[a,2]
            i=y*w-z*v;l=z*u-x*w;m=x*v-y*u
            dx=n[a,0]+n[b,0]+n[c,0]
            dy=n[a,1]+n[b,1]+n[c,1]
            dz=n[a,2]+n[b,2]+n[c,2]
            mag=max(1.e-5,math.sqrt(i*i+l*l+m*m))
            proj=(i*dx+l*dy+m*dz)/max(1.e-9,math.sqrt(dx*dx+dy*dy+dz*dz))
            B=proj/A[j];C=proj/mag;D=mag/A[j]
            if C<0.:
                out[k,2]+=1
                if A[j]>2.5:out[k,8]+=1
            if B<.13:
                out[k,3]+=1
                if A[j]>2.5:out[k,9]+=1
            if D<.10:
                out[k,4]+=1
                if A[j]>2.5:out[k,10]+=1
            if C<.6:
                out[k,5]+=1
                if A[j]>2.5:out[k,11]+=1
            b0=max(0.,.18-B);c0=max(0.,.50-C)
            term=b0*b0+.19*c0*c0
            out[k,13]+=term
            if term>out[k,15]:out[k,15]=term;peak[k,1]=j
    return out,peak


def target_fields(a,p,t,sparse_mode):
    # Remove controls with no coefficient anywhere on the measured fan.
    # Simulate tiny-value removal independently for the base and trial.
    s=Skin(a,p.ix)
    base=[];after=[]
    for i,field in enumerate(s.fields):
        original=field.numpy().reshape(len(a.names),-1,3)
        changed=original.copy()
        changed[np.ix_(t.cols,p.lut[t.ix])]+=t.p if not i else t.n
        for result,data in [(base,original),(after,changed)]:
            if sparse_mode:data[np.max(np.abs(data),axis=2)<(.00012 if i else 2.e-7)]=0.
            active=np.flatnonzero(np.any(data!=0.,axis=(1,2)))
            result.append((indices(active),tensor(data[active]).flatten(1)))
    return s,base,after


def pose(s,fields,B,M):
    ip,kp=fields[0]
    inn,kn=fields[1]
    R=M[...,:3]
    q=s.p+(B[:,ip]@kp).view(len(B),-1,3)
    n=s.n+(B[:,inn]@kn).view(len(B),-1,3)
    return (mul3(R,q)+M[...,3])*1000.,unit(mul3(R,n))


def report(a,p,o,label,rows,stats,peak,contacts,delta):
    best=stats.sum(0)
    print(label,'counts',np.rint(best[:12]).astype(int).tolist(),'hard frames',int((stats[:,:5].sum(1)>0.).sum()),
          'severity',best[12:].round(2).tolist(),flush=True)
    print('  top',rows[np.argsort(-stats[:,12]-stats[:,13])[:9]],flush=True)
    report=dict(stats=stats,which=rows,top_edge=p.ix[p.edges[peak[:,0]]],
                top_tri=p.ix[p.faces[peak[:,1]]],motion=delta)
    if contacts:
        z=np.concatenate(contacts)
        d=classify(a,z[:,0],z[:,1:])
        cluster,spread=zones(a,d['iv'],d)
        summary(a,d)
        use=spread<10.
        print('  local',[(x,int((use&(d['bound']<=x)).sum()),len(np.unique(d['rows'][use&(d['bound']<=x)])))
                         for x in [20,35,55,75,97,115]],flush=True)
        included=p.lut[a.edges]>=0
        rim=a.edges[included.any(1)&~included.all(1)]
        trimmed=np.isin(d['iv'],rim).any(1)
        moved=p.active[p.lut[d['iv']]].any(1)
        clipped=np.isin(d['cc'],d['cc'][trimmed])
        edited=np.isin(d['cc'],d['cc'][moved])
        core=use&(d['bound']<=75.)&~clipped&edited
        print('  complete local components on moving fans',core.sum(),
              'poses',len(np.unique(d['rows'][core])),flush=True)
        report.update(**d,zone=cluster,spread=spread,clipped=clipped,edited=edited)
    elif label.endswith('new') or o.baseline:print('  crossings clear',flush=True)
    np.savez_compressed(path(a.who,o.tag,label+'.npz'),**report)


def sweep(a,r,p,t,cache,rows,label,o,movie=None):
    start=time.monotonic()
    s,src,dst=cache
    jobs=[('old',src),('new',dst)] if o.before else [('new',dst)]
    logs={k:SimpleNamespace(stats=[],peak=[],contacts=[]) for k,_ in jobs}
    delta=[]
    same_normals=not np.any(t.n)
    inputs=(p.edges,p.faces,p.L.numpy(),p.A.numpy())
    for begin in range(0,len(rows),o.batch):
        sel=rows[begin:begin+o.batch]
        if movie is None:m,c=read(a,r,sel)
        else:m,c=movie[0][sel],movie[1][sel]
        mats=dual_skin(tensor(m[:,:,:3,:]),tensor(quat(m[:,:,:3,:3])),s.j,s.w,s.d)
        B=tensor(c)
        for stage,fields in jobs:
            q,N=pose(s,fields,B,mats)
            loc=logs[stage]
            stats,peak=inspect_all(to_np(q),to_np(N),*inputs)
            loc.stats.append(stats)
            loc.peak.append(peak)
            if stage=='new' or o.baseline:
                h,iv=collect(to_np(q),p.surface,sel)
                if len(h):loc.contacts.append(np.c_[h,p.ix[iv]])
            if stage=='old':q0=q;N0=N
        if o.before:
            distance=(q-q0).norm(dim=2).max(1).values
            if same_normals:
                assert torch.equal(N,N0)
                angle=torch.ones(len(N))
            else:angle=dot(N,N0).min(1).values
            delta.append(to_np(torch.stack([distance,angle],1)))
        if not begin or (begin//o.batch)%80==0 or begin+len(sel)==len(rows):
            print(label,begin+len(sel),'/',len(rows),'sec',round(time.monotonic()-start,2),
                  'cuts',sum(map(len,logs['new'].contacts)),flush=True)
    sizes=np.concatenate(delta) if delta else np.empty((0,2))
    if len(sizes):
        ang=np.degrees(np.arccos(sizes[:,1].clip(-1.,1.)))
        print(label,'peak mm / angular shift',np.percentile(np.c_[sizes[:,0],ang],[50,95,99,100],axis=0).round(5).tolist(),flush=True)
    for stage,_ in jobs:
        loc=logs[stage]
        report(a,p,o,label+'-'+stage,rows,np.concatenate(loc.stats),np.concatenate(loc.peak),loc.contacts,sizes)


def execute(o):
    a=ready(o.who,o.reference or BASE[o.who])
    r=Reader(a,o.timeline)
    t=stacked(a,o.layers)
    if o.expand:
        assert o.reference and o.reference.startswith(PREFIX)
        f=W/'work'/o.reference/a.who/(o.reference+'-Crease.npz')
        ids=np.union1d(t.ix,archive(f)['ix'])
        slots=np.searchsorted(ids,t.ix)
        for key in ['p','n']:
            v=np.zeros((len(t.cols),len(ids),3),dtype='f')
            v[:,slots]=getattr(t,key)
            setattr(t,key,v)
        t.ix=ids
    p=measure_patch(a,t,o.halo,o.halo>0.)
    cache=target_fields(a,p,t,o.sparse)
    print(o.who,'patch',len(t.ix),'audit',p.n,len(p.edges),len(p.faces),flush=True)
    G=None
    if o.report:
        F,G=basis(a,r)
        effect=report_delta(a,t,F,G,r)
    if o.film:
        M,C,L=take_data(a,'staged34')
        sweep(a,r,p,t,cache,np.arange(len(M)),'film',o,(a.canonical(M.astype(float)).astype('f'),C))
    if o.bank:
        M,C,L=battery(a)
        sweep(a,r,p,t,cache,np.arange(len(M)),'bank',o,(M,C))
    if o.library:
        if o.library=='all':rows=np.arange(r.steps[-1])
        elif o.library=='spread':
            if G is None:
                F,G=basis(a,r)
                effect=effects(t,G)
            rows=target_rows(a,r,G,o.interval,o.extra,effect)
        elif o.library=='risk':rows=archive(path(o.who))['checked']
        else:
            source=archive(path(o.who,o.library,'library-new.npz'))
            rows=source['which']
            if o.compact:
                flags=source['stats'][:,:5].sum(1)>0.
                hot=np.r_[rows[flags],source.get('rows',np.empty(0,int))]
                audit=archive(path(o.who,o.compact,'library-new.npz'))['which']
                rows=np.union1d(hot,audit)
        if o.anchors:
            extra=np.add.outer(o.anchors,np.arange(-18,19)).clip(0,r.steps[-1]-1)
            rows=np.union1d(rows,extra.ravel())
        sweep(a,r,p,t,cache,rows[::o.stride],'library',o)
    if o.palms:
        a.morphs('POSITION')[np.ix_(t.cols,t.ix)]+=t.p
        path(a.who,o.tag,'hands.json').write_text(json.dumps(hands(a,'staged34'),indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tag')
    ap.add_argument('--layers',required=True,nargs='+')
    ap.add_argument('--who',choices=PAIR,default='ms-color')
    ap.add_argument('--film',action='store_true')
    ap.add_argument('--library')
    ap.add_argument('--timeline',default='set100')
    ap.add_argument('--reference')
    ap.add_argument('--expand',action='store_true')
    ap.add_argument('--compact')
    ap.add_argument('--anchors',nargs='+',type=int)
    ap.add_argument('--bank',action='store_true')
    ap.add_argument('--palms',action='store_true')
    ap.add_argument('--report',action='store_true')
    ap.add_argument('--sparse',action='store_true')
    ap.add_argument('--before',action='store_true')
    ap.add_argument('--baseline',action='store_true')
    ap.add_argument('--batch',type=int,default=48)
    ap.add_argument('--stride',type=int,default=1)
    ap.add_argument('--halo',type=float,default=0.)
    ap.add_argument('--interval',type=int,default=83)
    ap.add_argument('--extra',type=int,default=154)
    execute(ap.parse_args())
