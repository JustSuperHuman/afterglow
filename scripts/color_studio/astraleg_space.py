"""Trace a local contact to its pre-edit and post-edit material coordinates."""
import argparse
import numpy as np
from astraleg_audit import *
from astraleg_sculpt import pose_map,transform,mapping
from rig import control_names


def delta(tag,a,ids,side,w):
    if tag=='legAstraBase':return np.zeros((len(w),len(ids),3),dtype='f')
    name=f'legAstra-{side}.npz'
    file=BASE/tag/a.who/name
    if not file.is_file():file=W/'work'/tag/a.who/name
    with np.load(file)as d:
        idx=mapping(d['ix'],len(a.p))[ids]
        ix=idx>=0
        coefs=w[:,[a.names.index(k)for k in d['names']]]
        out=np.zeros((len(w),len(ids),3),dtype='f')
        out[:,ix]=(coefs@d['p'].reshape(coefs.shape[1],-1)).reshape(len(w),-1,3)[:,idx[ix]]
        out[:,ix]+=d['baseP'][idx[ix]]
        return out*1000.


def run(opt):
    torch.set_num_threads(1)
    set_num_threads(1)
    side=opt.side
    a=ready(opt.who,SOURCES[opt.who])
    ids,f=region(a,'Foot',1 if side=='Left'else -1)
    p=a.p[ids]*1000.
    surf=Surface(p,f)
    m,w,labels=bank(a,'pathTrialJ')
    rows=[labels.index('test/holdout/'+str(n)) if n>=0 else -n for n in opt.cases]
    m,w=m[rows],w[rows]
    R,q=pose_map(a,ids,m,w)
    cols=[a.names.index(k)for k in control_names(a,'Toes',side)]
    print('toe channels',w[:,cols].round(5))
    cols=[a.names.index(k)for k in control_names(a,'Ankle',side)]
    print('ankle channels',w[:,cols].round(5))
    fields={}
    used=[]
    for tag in opt.tags:
        field=delta(tag,a,ids,side,w)
        v=q+transform(R,field)
        fields[tag]=field
        for j,x in enumerate(v):
            e,t=surf.pairs(x)
            print(tag,opt.cases[j],len(e),flush=True)
            if len(e):
                print('edges',e[:3],'faces',t[:3])
                used.extend(np.unique(np.r_[e.ravel(),t.ravel()]).tolist())
    ix=np.unique(used).astype(int)[:18]
    for i in ix:
        print(ids[i],p[i].round(3),' '.join('%s'%v[0,i].round(3)for v in fields.values()))
    if len(ix):
        ctr=p[ix].mean(0)
        r=np.linalg.norm((p-ctr)/np.array([9.,10.,13.]),axis=1)
        fade=step((1.64-r)/1.06)[None,:,None]
        for tag in opt.tags[:-1]:
            h=[]
            for amount in (.2,.4,.6,.8,1.):
                trial=fields[opt.tags[-1]]
                blend=trial+fade*amount*(fields[tag]-trial)
                v=q+transform(R,blend)
                h.append(int(surf.count(v.astype('f')).sum()))
            print('blend',tag,'ctr',ctr.round(2),'hits',h)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tags',nargs='+',default=['legAstraBase','legAstra4','legAstra6','legAstra8','legAstra9'])
    p.add_argument('--who',default=PAIR[0],choices=PAIR)
    p.add_argument('--side',default='Left',choices=SIDES)
    p.add_argument('--cases',type=int,nargs='+',default=[1134])
    run(p.parse_args())
