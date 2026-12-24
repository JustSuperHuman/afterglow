"""Offline contact anchors used in step fitting and in the motion report.

Use the toe and heel proxies for sliding, and the ankle's clip-relative
height and low-speed stance weight, as in Choreographer.measureContacts.
All guide coordinates and displacements are in millimetres.
"""
import argparse,json
import numpy as np
from studio import W,PAIR

def support(D):
    x=D['P'][:,:,2]
    prior=D['prev'];nxt=np.argsort(prior)
    lo=np.empty_like(x[:,:,1])
    for i in np.flatnonzero(prior>np.arange(len(prior))):
        seg=slice(i,prior[i]+1)
        y=x[seg,:,1]
        lo[seg]=np.sort(y,axis=0)[int(.12*len(y))]
    speed=np.linalg.norm((x[nxt]-x[prior])[:,:,[0,2]],axis=-1)*.03
    def gate(z):
        t=z.clip(0.,1.)
        return 1.-t*t*(3.-2.*t)
    w=gate((x[:,:,1]-lo)/100.)*gate(speed/.65)
    return w

def stats(a,tag,src):
    with np.load(W/'work'/src/(a+'-footwork.npz')) as f:
        D={k:f[k]for k in ['P','prev','Q','rad','gap']}
    with np.load(W/'work'/tag/(a+'-step.npz'))as f:
        ids=f['rows']
        m=np.zeros((len(D['P']),2,16));m[ids]=f['shift']
        up=f['pressure']
    w=support(D)
    foot=m[:,:,3:6]
    heel=m[:,:,9:12]/.56
    toe=m[:,:,6:9]/.64
    prev=D['prev'];nxt=np.argsort(prev)
    count=(np.linalg.norm(foot,axis=-1)>2.)
    print(a,tag,'moved',int(count.sum()),'planted samples',int((w>.35).sum()),'moved',int((count&(w>.35)).sum()),flush=True)
    def report(name,s):
        v=np.linalg.norm(s,axis=-1)
        drift=np.linalg.norm(s-s[prev],axis=-1)
        pace=np.linalg.norm(s[nxt]+s[prev]-2.*s,axis=-1)
        worst=w*(v+2.3*drift)
        rows=worst.max(1).argsort()[::-1][:5]
        print(name,'max move shift pace mm',np.round([v.max(),drift.max(),pace.max()],2),
              'planted',np.round([(v*w).max(),(drift*w).max(),(pace*w).max()],2),
              'worst',rows,flush=True)
        return rows
    report('knee',m[:,:,:3])
    rows=report('foot',foot)
    report('heel',heel)
    report('toe',toe)
    for i in rows[:3]:
        print(i,'stance',w[i].round(2),'shift',foot[i].round(2).tolist(),'delta',(foot[i]-foot[prev[i]]).round(1).tolist(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tags',nargs='+')
    p.add_argument('--source',default='step134')
    p.add_argument('--who',nargs='+',choices=PAIR,default=PAIR)
    o=p.parse_args()
    for who in o.who:
        for tag in o.tags:stats(who,tag,o.source)

