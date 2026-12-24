"""Read-only sparse support for pose extremes identified across the complete bank."""
from astraskin_dense_hazards import *
from astraskin_dense_groups import *

def cases(kind):
    with np.load(OUT/'original-shoot101-hazards.npz') as z:
        stats=z['results']
    key=2 if kind=='nape' else 8
    rows=[]
    for l,r in runs(np.flatnonzero(stats[:,key]<.095)):
        j=l+int(stats[l:r+1,key].argmin())
        rows.extend([l,j,r])
    contacts=json.loads((OUT/f'original-shoot101-{kind}-events.json').read_text())['events']
    rows+=list(int(c['row'])for c in contacts)
    rows.extend([53190,47174,47052])
    return np.unique(rows)
def cache_hazards(a,kind):
    p=region(a,kind)
    rows=cases(kind)
    r=Reader(a,'set100')
    m=a.canonical(r.matrices(rows),'Spine2')
    X=complete_weights(a,m,r.coefs(rows),r.spec['shapes'])
    body=Live(a,p.ids,normals=True)
    nraw=body.fields[1].numpy()
    qout,nout,rout=[],[],[]
    for j in range(0,len(rows),12):
        sl=slice(j,j+12)
        q,R=body.pose(m[sl],X[sl],maps=True)
        N=body.normal.numpy()+(X[sl][:,body.active]@nraw).reshape(len(q),-1,3)
        n=norm(np.einsum('bvij,bvj->bvi',R,N))
        qout.append(q*1000.)
        nout.append(n.astype('f'))
        rout.append(R)
    np.savez(OUT/f'shoot101-{kind}-cases.npz',q=np.concatenate(qout),n=np.concatenate(nout),R=np.concatenate(rout),
             k=X[:,p.cols],rows=rows,raw=p.raw)
    print('saved',kind,len(rows),'poses',flush=True)
def all_cases(kind):
    p=cached('shoot101',kind)
    with np.load(OUT/f'shoot101-{kind}-cases.npz')as file:
        assert np.array_equal(p.raw,file['raw'])
        for key in ('q','n','R','k','rows'):setattr(p,key,file[key])
    return p
def summary(p,q):
    surf=Surface(p.b,p.faces)
    c=surf.count(q.astype('f'))
    for u,v in runs(p.rows[c>0]):
        ix=np.flatnonzero((p.rows>=u)&(p.rows<=v))
        i=ix[np.argmax(c[ix])]
        e,t=surf.pairs(q[i])
        x,y=p.b[e].mean(1),p.b[t].mean(1)
        j=np.argmax(length(x-y))
        print(u,v,int(p.rows[i]),'peak',c[i],np.rint([x[j],y[j]]).astype(int).tolist(),flush=True)
    return c
if __name__=='__main__':
    a=ready('mr-color','shoot101')
    for kind in ('nape','chest'):
        cache_hazards(a,kind)
        p=all_cases(kind)
        A=first(kind)
        q=combine(p,[A])
        stats=summary(p,q)
        print(kind,'candidate residual',stats.sum(),flush=True)
        del p,A,q,stats
        gc.collect()
