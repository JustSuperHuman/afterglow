"""Isolated free-leg probe of the lateral belt. Read only the most recent motion bank."""
from legAstraReachFanTrace import *
from legAstraReachRule import sample
from clay import vertex_normals


def fan_mask(who,local):
    x,y,z=local.T
    if who=='ms-color':
        k=step((x-100.)/34.)*step((y-5.)/44.)*step((218.-y)/45.)*step((z-30.)/49.)
    else:
        k=step((x-96.)/32.)*step((y-2.)/35.)*step((174.-y)/45.)*step((z+4.)/34.)
    return k


def edge_set(f):
    edg=np.concatenate([np.sort(f[:,[i,(i+1)%3]],axis=1)for i in range(3)])
    return np.unique(edg,axis=0)


def fan_data(a,r,side,opt):
    p=center(a,side,depth=.412)
    gate=fan_mask(a.who,p.local)
    if opt.expand and side=='Right'and a.who=='ms-color':
        x,y,z=p.local.T
        gate=np.maximum(gate,step((x-50.)/28.)*step((y-40.)/33.)*step((212.-y)/39.)*step((z-126.)/24.))
    selected=gate>0.
    for _ in range(5):selected[p.faces[selected[p.faces].any(1)]]=True
    take=np.flatnonzero(selected)
    ix=p.ids[take]
    lut,f=graph(a,ix)
    e=edge_set(f)
    d=np.load(path('FanTrace',a.who)/f'legAstraReachFields{side}.npz')
    F=d['f']
    swing=d['ph']
    rows=np.flatnonzero((swing>0.)|(F[:,0]>.8)&(F[:,2]>.25)&(F[:,15]<.86)&(F[:,7]>82.))
    pick=[60752,60990,61052,61054,61710,62522,62549,61141,61169]if side=='Right'else [61024,62910,61020]
    pick=np.array(pick)
    rows=np.union1d(rows,pick)
    m,c=motion(a,r,rows)
    X=Live(a,ix,normals=True)
    q=[];H=[];n=[]
    for j in range(0,len(rows),24):
        sl=slice(j,j+24)
        pos,M=X.pose(m[sl],c[sl],maps=True)
        q.append(pos*1.e3)
        H.append(M)
        n.append(X.pose(m[sl],c[sl])[1])
    H=np.concatenate(H)
    n=np.concatenate(n)
    q=np.concatenate(q)
    assert np.max(abs(feature(a,m,side)-F[rows]))<.00001
    cams=np.array(cameras(a,m,side))
    en=ns=effects=None
    if a.who=='ms-color'and opt.layer:
        sub=NS(ids=ix,lut=lut)
        delta,normals=coat(a,sub,c,opt.layer)
        q+=np.einsum('bvij,bvj->bvi',H,delta)*1.e3
        n=norm(n+np.einsum('bvij,bvj->bvi',H,normals))
    where=np.searchsorted(rows,pick)
    full=Live(a,p.ids,normals=True)
    allQ,allN=full.pose(m[where],c[where])
    allQ*=1.e3
    allQ[:,take]=q[where]
    allN[:,take]=n[where]
    out=path(opt.out,a.who)
    np.savez(out/f'legAstraReachFan{side}Data.npz',rows=rows,angles=swing[rows],gates=F[rows],
        ix=ix,raw=a.first[ix],faces=f,edges=e,q=q,R=H,n=n,bind=p.bind[take],local=p.local[take],
        mask=gate[take],cams=cams,pick=pick,take=take,allQ=allQ,allN=allN,allF=p.faces,where=where)
    print(a.who,side,'total',len(rows),len(ix),'active',(gate>0.).sum(),'anchors',pick,flush=True)


def measures(a,r,opt):
    for side in opt.sides:
        out=path('FanTrace',a.who)
        dest=out/f'legAstraReachFields{side}.npz'
        if not dest.exists():
            fields=[]
            for j in range(0,len(r.store),1500):fields.append(feature(a,r.matrices(slice(j,j+1500)),side))
            f=np.concatenate(fields)
            ph=np.zeros(len(r.store))
            with np.load(path('Verify18',a.who)/f'legAstraReach{side}Check.npz')as z:
                ph[z['rows']]=z['angle']
            np.savez(dest,f=f,ph=ph)
        fan_data(a,r,side,opt)


if __name__=='__main__':
    p=parser()
    p.add_argument('--sides',nargs='+',default=['Right','Left'])
    p.add_argument('--layer',default='waistAstraDenseFold28')
    p.add_argument('--expand',action='store_true')
    p.set_defaults(out='Fan163',bank='set163')
    opt=p.parse_args()
    for who in opt.who:
        a=ready(who,opt.base)
        r=Reader(a,opt.bank)
        measures(a,r,opt)
        del a,r
        gc.collect()
