"""Replay the distal arm and hand against the moving upper-arm envelope in the chest frame."""
from astraskin_upper_bend import *
def dense_angles(p):
    e=np.flatnonzero(np.isin(p.active,['Bend'+p.side+'Elbow150','Bend'+p.side+'Elbow158']))
    return p.weights[:,e].sum(1)
def capture_far(a,lib,p,label='deep',cases=None):
    wide=label=='wide'
    if cases is not None:
        r=np.asarray(cases)
        wide=True
    elif wide:
        r=np.flatnonzero(dense_angles(p)>.20)
        r=np.unique(np.r_[r,p.film[:p.staged][::7],p.exterior,p.risk])
    elif label=='deep':
        col=list(p.active).index('Bend'+p.side+'Elbow158')
        r=np.unique(np.r_[np.flatnonzero(p.weights[:p.dense,col]>1.e-7),p.axis[p.angles>=149.5]])
    else:
        r=np.asarray(json.loads(label),int)
    # Only potentially meeting frames need the full hand and forearm mesh.
    x=a.p[:,0]*p.sign*1000.
    far=(x>367.)&(a.p[:,1]>1.2)&(a.p[:,1]<1.69)
    ids=np.flatnonzero(far)
    lut=np.full(len(x),-1,np.int32);lut[ids]=np.arange(len(ids))
    f=lut[a.f[far[a.f].all(1)]]
    skin=Skin(a,ids,device='cpu')
    kin=lib.clock
    q=[];n=[]
    count=np.sum(r<p.dense)
    print(p.side,label,'far',len(ids),len(f),'poses',len(r),'dense',count,flush=True)
    for ii in (r[r<p.dense],r[r>=p.dense]):
        for i in range(0,len(ii),42):
            sel=ii[i:i+42]
            if sel[0]<p.dense:
                M=kin.matrices(sel)
                w=complete_weights(a,M,kin.coefs(sel),kin.spec['shapes'])
            else:M,w=lib.m[sel-p.dense],lib.w[sel-p.dense]
            raw=np.linalg.inv(M[:,a.idx['Spine2'],None])@M
            v,b=map(to_np,skin.evaluate(raw,w))
            q.append(v*1000.)
            if not wide:n.append(b)
    if cases is not None:
        return SimpleNamespace(ids=ids,f=f,b=a.p[ids]*1000.,q=np.concatenate(q),rows=r,source=p.source)
    name=OUT/f'{p.name}-{label}-distal.npz'
    np.savez(name,ids=ids,f=f,b=a.p[ids]*1000.,q=np.concatenate(q),n=np.concatenate(n)if n else [],rows=r,source=p.source)
def read_far(p,tag='deep'):
    with np.load(OUT/f'{p.name}-{tag}-distal.npz')as data:
        z=SimpleNamespace(**dict(data))
    assert np.array_equal(z.source,p.source)
    return z
def crossing(p,z,label,d):
    b=np.vstack([p.b,z.b]);f=z.f+p.n
    t=SimpleNamespace(ids=np.arange(p.n),index=np.arange(p.n))
    ids=(p.offset[:,0]<175.)&(p.offset[:,0]>-34.)
    g=p.f[ids[p.f].all(1)]
    mask=np.zeros(p.n,bool);mask[d.ids]=np.any(d.d!=0.,axis=(0,2))
    g=g[mask[g].any(1)]
    surfaces=[Surface(b,f,edges(g)),Reverse(b,g,edges(f))]
    wrapper=SimpleNamespace(ids=np.arange(len(b)),surfaces=surfaces)
    groups=[]
    for key,fixed in [('base',None),(label,d)]:
        blk=posed_block(p,t,fixed)
        records=[]
        for j in range(0,len(z.rows),67):
            sel=slice(j,j+67)
            rows=z.rows[sel]
            q,_,_=blk.transform(rows,fast=True,normals=False)
            v=np.concatenate([q,z.q[sel]],1)
            collect(wrapper,records,rows,v)
        data=np.vstack(records)if records else np.zeros((0,6),int)
        r=data[:,0];iv=data[:,1:]
        print(p.side,key,'distal',len(r),len(np.unique(r)),'dense',(r<p.dense).sum(),'film',((r>=p.dense)&(r<p.hinge)).sum(),
              'hinge',(r>=p.hinge).sum(),flush=True)
        if len(r):
            u,c=np.unique(r,return_counts=True)
            print('risk',list(zip(u[:19].tolist(),c[:19].tolist())),'peak',int(u[c.argmax()]),int(c.max()),flush=True)
        groups.append(data)
    un=np.setdiff1d(groups[1][:,0],groups[0][:,0])
    if len(un):print('new',un[:21],flush=True)
    np.savez(OUT/f'{p.name}-{label}-distal-{len(z.rows)}.npz',initial=groups[0],after=groups[1],samples=z.rows)
    return groups
if __name__=='__main__':
    parser=select_arguments();parser.add_argument('label')
    parser.add_argument('--capture',action='store_true')
    parser.add_argument('--samples',default='deep')
    parser.add_argument('--bank',default='set181')
    args=parser.parse_args()
    if args.capture:
        a=combined(args.bank);lib=library(a,args.bank)
        for side in args.sides:
            p=upper(side,args.bank,keys='all')
            capture_far(a,lib,p,args.samples)
            del p
            gc.collect()
        del a,lib
        gc.collect()
    for side in args.sides:
        p=upper(side,args.bank,keys='all')
        z=read_far(p,args.samples)
        d=result(p,args.label)
        crossing(p,z,args.label,d)
        del p,z,d
        gc.collect()
