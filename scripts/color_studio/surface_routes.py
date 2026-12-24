"""Offline shoulder/arm path study. Reuse the measured skin for each trial.

A curvature cue or an initial separation plane can be inadequate when the
wrist has to pass around a knee. Recast after each solve on the actual skin.
"""
from studio import *
from types import SimpleNamespace
from numba import set_num_threads
from bend_view import ready
from motion_replay import Preview
from scan_poses import classify,Surface
from gpu_crossings import FastSurface
from threadpoolctl import threadpool_limits
from collections import Counter
from cycle_eval import Reader
import arm_envelope,arm_waypoint,torch,time,argparse

class Guard:
    def __init__(self,who,tag):
        a=ready(who,tag)
        self.a=a
        keep=a.first<a.offsets[4]
        ids=self.ids=np.flatnonzero(keep)
        iv=np.full(len(keep),-1);iv[ids]=np.arange(len(ids))
        f=iv[a.f[keep[a.f].all(1)]]
        self.surf=Surface(a.p[ids],f)
        self.fast=FastSurface(self.surf)
        self.skin=Skin(a,ids,normals=False)
        names,self.g=classify(a,ids)
        self.g[a.first[ids]<a.offsets[1]]=len(names)
        self.names=np.append(names,'head')
        self.header=None
        print(who,len(ids),'points',len(f),'faces',flush=True)
    def crossings(self,bank,sel,study):
        a=self.a;surf=self.surf
        h=len(self.names)-1
        if self.header is None:self.header=np.array([bank.name(i)for i in range(len(bank.store))])
        r=[];iv=[];classes=[]
        for j in range(0,len(sel),12):
            s=sel[j:j+12]
            m=bank.matrices(s);w=complete_weights(a,m,bank.coefs(s),bank.spec['shapes'])
            q=self.skin.evaluate(m,w,False)[0]
            hits,data=self.fast.record(q)
            for b in np.flatnonzero(hits):
                edge,tri=data[b,:hits[b]].T
                x=surf.edges[edge];y=surf.f[tri]
                good=(self.g[x[:,0]]!=h)|(self.g[y[:,0]]!=h)
                if not good.any():continue
                x=x[good];y=y[good]
                r.append(np.full(len(x),s[b]))
                iv.append(np.column_stack([x,y]))
                classes.append(np.sort(np.column_stack([self.g[x[:,0]],self.g[y[:,0]]]),1))
        r=np.concatenate(r)if r else np.zeros(0,int)
        z=np.concatenate(iv)if iv else np.zeros((0,5),int)
        classes=np.concatenate(classes)if classes else np.zeros((0,2),int)
        points=a.p[self.ids[z]]
        span=1000*np.linalg.norm(points[:,:2].mean(1)-points[:,2:].mean(1),axis=1)
        p=W/'metrics'/(a.who+'-'+study+'.npz')
        assert not p.exists()
        np.savez(p,iv=a.first[self.ids[z]],rows=r,parts=self.names,pair=classes,span=span,indices=sel,labels=self.header)
        idx=span>151.
        which,c=np.unique(r[idx],return_counts=1)
        print('CONTACT',study,len(sel),'poses',len(r),'hits',len(np.unique(r)),'frames',int(idx.sum()),'large cuts',len(which),'poses',list(zip(which.tolist(),c.tolist()))[:32],flush=True)
        return r,span

def select(a,field,o):
    q=np.load(W/'work'/field/(a.who+'-fit.npz'))
    seeds=[q['centers']//2]
    for ref in o.include:
        wall=np.load(W/'work'/ref/(a.who+'-envelope.npz'))
        seeds.append(wall['rows'])
    if o.seeds:seeds.append(np.array(o.seeds))
    near=np.unique(np.concatenate(seeds))
    large=np.flatnonzero(abs(q['shift']).max((1,2))>o.threshold)
    rows=np.union1d(large,(near[:,None]+np.arange(-o.span,o.span+1)).ravel())
    return rows[(rows>=0)&(rows<len(q["shift"]))]

def test(a,model,g,o,cfg):
    idx=str(cfg['id'])
    label=cfg.get('label','skim'+idx)
    tag=cfg.get('field','reach'+idx)
    study=o.tag+'-'+o.source+'-'+label
    with (W/'test'/(label+a.who[:2]+'Fit.log')).open('w',encoding='utf8') as stream:
        if cfg.get('fit'):
            import contextlib,shlex
            options=arm_waypoint.options([tag,'--who',a.who,*shlex.split(cfg['fit'])])
            with contextlib.redirect_stdout(stream):arm_waypoint.run(model,options)
    rows=select(a,tag,o)
    bank=Preview(a.who,o.source,tag)
    if len(rows)<52000:bank.gather(rows)
    r,span=g.crossings(bank,rows,study)
    if len(r) and span.max()>108. and not o.dry:
        opt=SimpleNamespace(source=o.source,bank=o.source,field=tag,study=study,dest=label+'Edge',limit=None,pick=None)
        try:arm_envelope.build(a,opt,bank=bank)
        except ValueError as ex:
            if 'no crossed arm' not in str(ex) and 'not enough values to unpack (expected 9, got 0)' not in str(ex):raise
            print('no usable arm constraints',ex,flush=True)

if __name__=='__main__':
    import faulthandler
    faulthandler.dump_traceback_later(140,repeat=True)
    p=argparse.ArgumentParser()
    p.add_argument('recipe')
    p.add_argument('--who',choices=PAIR,nargs='+',default=PAIR)
    p.add_argument('--source',default='march177')
    p.add_argument('--tag',default='figure177')
    p.add_argument('--include',nargs='+',default=['mini181Edge'])
    p.add_argument('--seeds',nargs='+',type=int)
    p.add_argument('--span',type=int,default=5)
    p.add_argument('--threshold',type=float,default=.003)
    p.add_argument('--dry',action='store_true')
    o=p.parse_args()
    plan=json.loads((W/'work'/(o.recipe+'.json')).read_text())
    torch.set_num_threads(3);set_num_threads(3)
    with threadpool_limits(1,user_api='blas'):
        for w in o.who:
            t=time.monotonic()
            g=Guard(w,o.tag)
            model=Model(w,'trial52',weld=False)
            for cfg in plan[w]:
                test(g.a,model,g,o,cfg)
                print('time',w,cfg['id'],round(time.monotonic()-t,2),flush=True)
            del g,model
            torch.cuda.empty_cache()
