"""Collect lower-body dimensions and near-contact surfaces at source cadence."""
from step_arc import *
from stride_train import guide_field
from stance_guard import rules
from sole_contact import guides_foot
from cycle_eval import Reader
from survey_live import groups
from scipy.spatial.distance import cdist
import argparse,time

def fitted(a):
    G=np.array(rules(a,'shape43')['radius'])[:15]
    S=np.array(guides_foot(a.who))
    r=np.r_[G[:,4],S[:,4]]
    return G,S,r

def previous(who):
    label='through100' if who=='mr-color' else 'full100b'
    with np.load(W/'metrics'/f'{who}-trial52-set100-{label}.npz')as d:
        sel=np.isin(groups(d),['leg / other leg','feet together'])
        return np.unique(d['rows'][sel],return_counts=True)

def assemble(a,o):
    r=Reader(a,o.source)
    n=len(r.store)
    P,H=previous(a.who)
    active=np.zeros(n,int)
    active[P]=H
    G,S,rad=fitted(a)
    print('guides',np.round(rad,1),'old',len(P),flush=True)
    # Retain only moving pairs here, no geodesic neighbours of the pelvis.
    i,j=np.indices((len(rad),len(rad))).reshape(2,-1)
    size0=rad[i]+rad[j]
    old=time.monotonic();rows=[]
    for t in range(0,n,482):
        m=r.matrices(slice(t,t+482))
        x=factors(a,m)
        B=m[:,a.idx['Hips'],:3,:3]
        v,_=guide_field(a,m,G,S)
        p=np.stack([joints(a,m,s)[0].transpose(1,0,2)for s in SIDES],1)
        base=v[:,0,i]-v[:,1,j]
        distance=size(base)-size0
        where=np.argpartition(distance,18,axis=1)[:,:18]
        b=np.arange(len(x))[:,None]
        z=np.stack([i[where],j[where]],2).astype(np.int16)
        d=distance[b,where]
        rows.append((x.astype('f'),B,p,v,z,d.astype('f')))
        if t%14460==0:print('row',t,round(time.monotonic()-old,2),flush=True)
    X,B,P,Q,ij,gap=[np.concatenate(col)for col in zip(*rows)]
    min0=gap.min(1)
    print('pairs',int((min0<0).sum()),'among flagged',int((min0[active>0]<0).sum()),
          np.round(np.percentile(min0[active>0],[0,2,25,50,90,98,100]),1),flush=True)
    prev=r.adjacent()
    for g in [np.argsort(min0),np.argsort(-active)]:
        largest=[]
        for k in g:
            if any(abs(k-j)<9 for j in largest):continue
            largest.append(int(k))
            if len(largest)==10:break
        print([(k,r.name(k),int(min0[k]),ij[k,gap[k].argmin()].tolist(),int(active[k]))for k in largest],flush=True)
    f=W/'work'/o.dest/(a.who+'-footwork.npz')
    f.parent.mkdir(parents=True,exist_ok=True)
    assert not f.exists()
    np.savez(f,B=B,P=P,Q=Q,ij=ij,rad=rad,features=X,hits=active,gap=gap,prev=prev)
    print(f,round(time.monotonic()-old,1),flush=True)
def direct(a,o):
    r=Reader(a,o.source);G,S,rad=fitted(a)
    ids=previous(a.who)[0]
    src=r.matrices(ids)
    rng=np.random.default_rng(76)
    for mode in (0.,.01,1.):
        v=rng.normal(size=(len(src),2,5))*[63.,45.,82.,.26,.18]*mode
        m=place(a,src,v)
        for side in SIDES:
            h,k,f=joints(a,m,side)[0]
            u,w,z=joints(a,src,side)[0]
            foot=a.idx[side+'Foot'];shin=a.idx[side+'Leg'];upper=a.idx[side+'UpLeg']
            pi=1000.*position(m[:,shin],a.jp[foot])
            pk=1000.*position(m[:,upper],a.jp[shin])
            errs=[size(h-u),size(k-pk),size(f-pi),abs(size(k-h)-size(w-u)),abs(size(f-k)-size(z-w))]
            print(a.who,side,mode,'error mm',np.max(errs,axis=1),'min y',float((f-z)[:,1].min()),flush=True)
            assert np.max(errs)<.002
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest')
    p.add_argument('--who',nargs='+',default=PAIR,choices=PAIR)
    p.add_argument('--source',default='march128')
    o=p.parse_args()
    for who in o.who:
        a=Model(who,'trial52',weld=False)
        direct(a,o);assemble(a,o)
