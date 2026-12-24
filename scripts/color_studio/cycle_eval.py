"""Dense source-clock checks for retargeting. Include transitions and loop seams."""
import json,time,numpy as np,argparse
from studio import W,PAIR,Model,SIDES,position
from stance_guard import size,rules,apply

def source_directory(tag):
    # Allow a verified local cache of the large read-only source clocks.
    # A partial copy, including one missing its completion marker, is ignored.
    import os
    location=os.environ.get('COLOR_CLOCK_CACHE')
    if location:
        from pathlib import Path
        p=Path(location)/tag
        if (p/'readback.ok').exists():return p
    return W/'test'/tag

class Reader:
    def __init__(self,a,tag):
        p=source_directory(tag)/(a.who+'-cycles')
        spec=json.loads(p.with_suffix('.json').read_text())
        self.spec=spec
        self.frames=spec['frames']
        self.steps=np.r_[0,np.cumsum(self.frames)]
        assert spec['joints']==a.joints
        stride=len(spec['shapes'])+len(a.joints)*16
        self.num=len(a.joints)*16
        self.store=np.memmap(p.with_suffix('.bin'),dtype='<f4',mode='r').reshape(-1,stride)
        assert self.steps[-1]==len(self.store)
        self.phrases=json.loads((W/'sources'/'clips.json').read_text())
    def matrices(self,s):
        return self.store[s,:self.num].reshape(-1,self.num//16,4,4).transpose(0,1,3,2).astype(float)
    def coefs(self,s):
        return self.store[s,self.num:].copy()
    def name(self,n):
        i=np.searchsorted(self.steps,n,side='right')-1
        return self.phrases[i]+' / '+str(n-self.steps[i])
    def adjacent(self):
        v=np.arange(self.steps[-1])-1
        v[self.steps[:-1]]=self.steps[1:]-1
        return v
    def selection(self,ids):
        ix=np.zeros(self.steps[-1],bool)
        for n in ids:ix[self.steps[n]:self.steps[n+1]]=True
        return np.flatnonzero(ix)

def trace(a,data,options):
    src=[];dst=[];actions=[]
    features=options['settings']
    gids=rules(a,options['profile'])
    ids=[a.idx[n] for n in ('Hips','Spine2','LeftLeg','RightLeg','LeftFoot','RightFoot','LeftToeBase','RightToeBase')]
    for j in range(0,data.steps[-1],1500):
        M=data.matrices(slice(j,j+1500))
        w=apply(a,M,gids,features)
        src.append(position(M[:,ids],a.jp[ids])*1000.)
        dst.append(position(w[:,ids],a.jp[ids])*1000.)
        u=M[:,ids,:3,:3]
        v=w[:,ids,:3,:3]
        actions.append(v@u.transpose(0,1,3,2))
    src=np.concatenate(src)
    dst=np.concatenate(dst)
    actions=np.concatenate(actions)
    return src,dst,actions

def stats(data,src,dst,actions):
    q=data.adjacent()
    change=dst-src
    diff=change-change[q]
    dist=size(change)
    delta=size(diff)
    acc=size(diff-diff[q])
    vel=size(dst-dst[q])
    init=size(src-src[q])
    angle=lambda R:np.rad2deg(np.arccos(np.clip((np.trace(R,axis1=-2,axis2=-1)-1.)*.5,-1.,1.)))
    turn=angle(actions)
    deg=angle(actions@actions[q].transpose(0,1,3,2))
    for k,idx in [('pelvis',[0]),('knee',[2,3]),('ankle',[4,5]),('toes',[6,7])]:
        def peek(x):
            z=x[:,idx].max(1)
            return np.percentile(z,[95.,99.,99.9,100.]).round(1)
        print(k,'affected',int(np.sum((turn[:,idx].max(1)>.2)|(dist[:,idx].max(1)>.5))),
           'mm',peek(dist),'step',peek(delta),'acc',peek(acc),'deg',peek(turn),'deg step',peek(deg),flush=True)
        x=delta if k!='pelvis' else deg
        idx0=x[:,idx].max(1)
        top=np.argsort(-idx0)
        used=[]
        for i in top:
            if all(abs(i-u)>8 for u in used):
                used.append(i)
                if len(used)==4:break
        print('  largest updates',[(int(i),data.name(i),round(float(idx0[i]),1),round(float(init[i,idx].max()),1),round(float(vel[i,idx].max()),1))for i in used],flush=True)
    print('feet, both heights below 105 mm')
    q=((src[:,4:6,1]<105.)&(src[:,6:8,1]<34.))
    print('drift',np.percentile(dist[:,4:6][q],[90,99,99.9,100.]).round(2),'vertical',np.round(abs(change[:,4:6,1][q]).max(),2),'max toe Y',np.round(abs(change[:,6:8,1][q]).max(),2))
def run(o):
    opts=json.loads((W/'test'/(o.test+'.json')).read_text())
    for who in o.who:
        a=Model(who,o.tag,weld=False)
        data=Reader(a,o.source)
        t=time.monotonic()
        src,dst,act=trace(a,data,opts[o.index])
        print(who,len(src),time.monotonic()-t,flush=True)
        stats(data,src,dst,act)
        file=W/'metrics'/f'{a.who}-{o.label}-leg-path.npz'
        np.savez(file,src=src,dst=dst,act=act)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('test');p.add_argument('index',type=int);p.add_argument('label')
    p.add_argument('--tag',default='motion35');p.add_argument('--source',default='dense35')
    p.add_argument('--who',nargs='+',default=PAIR)
    run(p.parse_args())
