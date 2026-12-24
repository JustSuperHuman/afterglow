"""Validate stance solvers with the actual fully-skinned opposite sides."""
from stance_guard import *
from stance_samples import argparse,time,coefficients,torch,set_num_threads,Surface,Skin,record,to_np
from pose_bank import bank

def crossing(a,M,X,cap=7000):
    ids=np.flatnonzero((a.p[:,1]<a.hy+.092)&(a.first>=a.offsets[1])&(a.first<a.offsets[4]))
    p=a.p[ids]*1000.
    lut=np.full(len(a.p),-1);lut[ids]=np.arange(len(ids))
    f=lut[a.f];f=f[(f>=0).all(1)]
    surf=Surface(p,f)
    z=a.hy*1000.-p[:,1]
    knee=(a.hy-a.knee)*1000.
    groups=np.searchsorted([103.,knee-125.,knee+126.,a.hy*1000.-157.],z)
    skin=Skin(a,ids,normals=False)
    result=[]
    for j in range(0,len(M),22):
        sel=slice(j,j+22)
        q=to_np(skin.evaluate(M[sel],X[sel],False)[0])
        counts,index=record(q,surf.edges,surf.f,surf.nodes,cap)
        for t,n in enumerate(counts):
            if n>cap:E,F=surf.pairs(q[t])
            else:
                left,right=index[t,:n].T
                E=surf.edges[left];F=surf.f[right]
            ix=p[E[:,0],0]*p[F[:,0],0]<0.
            pair=np.maximum(groups[E[ix,0]],groups[F[ix,0]])
            result.append(np.r_[np.bincount(pair,minlength=5),np.sum(~ix)])
    return np.array(result,dtype=int)
def trial(a,m,x,rows,settings,tag,check=True):
    started=time.monotonic()
    p=rules(a,tag)
    y=apply(a,m,p,settings)
    adj=np.flatnonzero(np.any(abs(y-m)>2.e-6,axis=(1,2,3)))
    y[adj]=helper_rotations(a,y[adj],{k:v for k,v in a.profile.items()if k!='Thumb'},copy=False)
    X=x.copy()
    X[adj]=coefficients(a,y[adj],9)
    dist=1000.*size(position(y,a.jp)-position(m,a.jp))
    f=dist[:,[a.idx[s+'Foot']for s in SIDES]]
    if not check:return y,X
    C=truth(a,rows)
    ids=np.union1d(adj,np.flatnonzero(C.sum(1)>0))
    ctr=crossing(a,y[ids],X[ids])
    active=ctr[:,:5].sum(1)>0
    later=np.zeros_like(C[:,0])
    later[ids]=ctr[:,:5].sum(1)
    print(a.who,tag,len(adj),'active of',len(m),'before',np.sum(C.sum(1)>0),int(C.sum()),'after',sum(active),sum(later),'new',np.sum((later>0)&(C.sum(1)==0)),
         'regions',np.count_nonzero(ctr,axis=0).tolist(),'shifts',np.round(np.percentile(np.max(f[adj],1),[50,90,98,100]),1),'sec',round(time.monotonic()-started,2),flush=True)
    print('row/before/after/foot mm',[(int(rows[i]),int(C[i].sum()),int(later[i]),round(float(f[i].max()),1)) for i in np.argsort(-later)[:32]if later[i]>0],flush=True)
    return y,X
def run(o):
    for who in o.who:
        a=Model(who,o.tag)
        M,X,labels=bank(a,o.cap)
        m,x,rows=live(o.cap,who)
        for spec in o.presets:
            table=json.loads((W/'test'/(spec+'.json')).read_text())
            for z in table:
                print(spec,z,flush=True)
                y,features=trial(a,m,x,rows,z['settings'],z['profile'],not o.skip)
        if o.save:
            M[rows]=y
            X[rows]=features
            dst=W/'perform'/'battery'/o.save
            dst.mkdir(parents=True,exist_ok=True)
            where=dst/(who+'-long.npz')
            assert not where.exists()
            np.savez(where,joints=a.joints,keys=a.names,mat=M,w=X,labels=labels)
        del M,X,a
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('presets',nargs='+')
    p.add_argument('--skip',action='store_true');p.add_argument('--save')
    p.add_argument('--tag',default='motion35');p.add_argument('--cap',default='wrist37')
    p.add_argument('--who',nargs='+',choices=PAIR,default=PAIR)
    opts=p.parse_args()
    torch.set_num_threads(4);set_num_threads(5)
    run(opts)

