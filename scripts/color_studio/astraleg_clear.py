"""Clear a compressed toe web or heel found by the full free-motion scan.

Limit the additional response to the existing ankle and toe keys. Weight
the six training clips and the most compressed toe creases as a prior.
"""
import argparse
from types import SimpleNamespace
import gc
import json
import numpy as np
import torch
from collision import Surface,set_num_threads
from domain import Patch
from elastic import Contact,current,distance_planes,diverse,prior,scan
from studio import PAIR,SIDES,step,norm
from astraleg_views import BASE,CAP,SOURCES,W,clips,ready
from astraleg_audit import load,bank,region
from astraleg_sculpt import Leg,mapping,pose_map,surface,transform,inverse


def rebuild_normals(a,p,m,w,ids,d,stage):
    X=w[:,p.cols].astype(float)
    selected=np.unique(np.r_[ids,diverse(X,35)])
    sample=np.concatenate([m[selected],stage[0]])
    coeff=np.concatenate([w[selected],stage[1]])
    F=coeff[:,p.cols].astype(float)
    target=[]
    for i in range(0,len(F),8):
        R,q=pose_map(a,p.ix,sample[i:i+8],coeff[i:i+8])
        dx=(F[i:i+8]@d.reshape(len(d),-1)).reshape(q.shape)
        q2=q+transform(R,dx)
        T=inverse(R)
        n0=norm(transform(T,surface(q,p.faces)))
        n1=norm(transform(T,surface(q2,p.faces)))
        target.append(n1-n0)
    y=np.concatenate(target).reshape(len(F),-1)
    fit=np.linalg.solve(F.T@F+.045*np.eye(len(d)),F.T@y)
    result=fit.reshape(d.shape).astype('f')
    result[:,p.mask<=0]=0.
    result[np.max(abs(result),axis=-1)<.00032]=0.
    return result


def solve(a,payload,side,group,ids,m,w,labels,stage):
    p=Patch(a,group,side)
    ankle=group=='Ankle'
    link=mapping(payload['ix'],len(a.p))[p.ix]
    legal=link>=0
    mask=step((p.p[:,1]-5.5)/10.)*step((165.-p.p[:,1])/39.)
    if ankle:mask*=step((a.head(side+'Foot')[2]*1000.+68.-p.p[:,2])/58.)
    p.mask*=mask*legal
    active=np.where(p.mask>.0001)[0]
    assert len(active)>0
    keys=[payload['names'].tolist().index(n)for n in p.names]
    tri=p.faces
    if ankle:
        material,faces=region(a,'Foot',1 if side=='Left'else -1)
        local=mapping(p.ix,len(a.p))[material]
        tri=local[faces]
        tri=tri[(tri>=0).all(1)]
        tri=tri[(p.p[tri,2]<a.head(side+'Foot')[2]*1000.+92.).all(1)]
    surf=Surface(p.p,tri)
    F=w[:,p.cols].astype(float)
    S=stage[1][:,p.cols].astype(float)
    extremes=[j for j,v in enumerate(labels)if v in {
                'test/holdout/'+str(n)for n in (624,626,633,636)}]
    library=np.vstack([F,np.tile(S,(250,1)),np.tile(F[extremes],(350,1))])
    H=prior(library,.0017)
    opt=SimpleNamespace(stretch=41. if ankle else 14.,bend=805. if ankle else 93.,
                        tol=.0006,iters=480)
    known=np.asarray(ids,int)
    probes=np.unique(np.r_[known,extremes,diverse(F,54),
                 np.argsort(np.linalg.norm(F[:,None]-F[known][None],axis=-1).min(1))[:88]])
    original=current(a,p,m[probes],w[probes])
    print(a.who,side,group,'initial rows',ids,flush=True)
    for attempt in range(5):
        mm,ww=m[known],w[known]
        q=current(a,p,mm,ww)
        rows,ix=scan(q,surf,np.arange(len(q)))
        if not len(rows):
            raise RuntimeError('The reported contact lies outside this region.')
        ref=distance_planes(a,p,mm,ww,surf,q,steps=(.94,.88,.80,.68,.53,.34,.18,0.))
        solver=Contact(a,p,surf,mm,ww,F[known],H,opt)
        for it in range(9):
            assert solver.add(rows,ix,q,ref,.29 if ankle else .045)
            d=solver.solve()
            d[:,p.mask<=.0001]=0.
            d[np.max(abs(d),axis=-1)<.0002]=0.
            check=solver.apply(q,d)
            rows,ix=scan(check,surf,np.arange(len(check)))
            peak=float(np.linalg.norm(check-q,axis=-1).max())
            print(a.who,side,it,'contacts',len(rows),'max shift',round(peak,4),flush=True)
            if not len(rows):break
        if len(rows):raise ArithmeticError('Could not separate these contacts.')
        # Check the same response against nearby and extreme poses.
        found=[]
        for begin in range(0,len(probes),14):
            sub=probes[begin:begin+14]
            R,_=pose_map(a,p.ix,m[sub],w[sub])
            offset=(F[sub]@d.reshape(len(d),-1)).reshape(len(sub),-1,3)
            v=original[begin:begin+len(sub)]+transform(R,offset)
            found.extend(sub[surf.count(v.astype('f'))>0].tolist())
        if not found:break
        print(a.who,'nearby',found,flush=True)
        known=np.unique(np.r_[known,found])
    assert not found
    stage_peak=float(np.linalg.norm((S@d.reshape(len(d),-1)).reshape(-1,3),axis=1).max())
    dn=rebuild_normals(a,p,m,w,known,d,stage)
    used=np.where(np.any((d!=0)|(dn!=0),axis=(0,2)))[0]
    assert legal[used].all() and p.p[used,1].max()<165.
    payload['p'][np.ix_(keys,link[used])]+=d[:,used]*.001
    payload['n'][np.ix_(keys,link[used])]+=dn[:,used]
    info=dict(region=group,drivers=p.names,vertices=len(used),maxShift=peak,exerciseEstimate=stage_peak,
              guidedRows=known.tolist(),validationRows=len(probes),maxKey=float(np.linalg.norm(d,axis=2).max()))
    print(a.who,side,group,info,flush=True)
    return info


def run(who,opt):
    torch.set_num_threads(opt.threads)
    set_num_threads(opt.threads)
    a=ready(who,SOURCES[who])
    m,w,labels=bank(a,'pathTrialJ')
    stage=[(M[::12],C[::12]) for _,M,C in clips(a)]
    stage=tuple(np.concatenate(x)for x in zip(*stage))
    folder=BASE/opt.dest/who
    folder.mkdir(parents=True,exist_ok=True)
    for side in opt.sides:
        payload=load(a,opt.src,side)
        report=BASE/opt.src/f'{who}-pathTrialJ-{side}Foot.json'
        rows=json.loads(report.read_text())['contacts']
        groups={'Ankle':[],'Toes':[]}
        toe=a.head(side+'ToeBase')[2]*1000.
        for v in rows.values():
            groups['Ankle'if v['location'][2]<toe-56. else 'Toes'].append(v['row'])
        stats=[]
        for group,ids in groups.items():
            if not ids:continue
            stats.append(solve(a,payload,side,group,ids,m,w,labels,stage))
        if stats:
            np.savez_compressed(folder/f'legAstra-{side}.npz',**payload)
            (folder/f'legAstraClear-{side}.json').write_text(json.dumps(stats,indent=2))
    del a
    gc.collect()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src')
    p.add_argument('dest')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--sides',nargs='+',choices=SIDES,default=SIDES)
    p.add_argument('--threads',type=int,default=3,choices=[1,2,3])
    opt=p.parse_args()
    assert opt.dest.isalnum()and opt.dest.startswith('legAstra')
    for who in ([opt.who]if opt.who else PAIR):run(who,opt)
