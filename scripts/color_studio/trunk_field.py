"""Pose-space controller for large hip and lumbar folds in imported motion.
The mirrored inputs are expressed in pelvis space. Nothing depends on a clip
name, elapsed time or pose history, so holds and seeking are deterministic.
"""
import json
import numpy as np
from studio import SIDES,relative,step,W,position,norm
def inputs(a,m):
    root=a.idx['Hips']
    rel=lambda k:relative(m,a.idx[k],root)
    d=rel('Spine2')[:,:,1]
    p=rel('Spine1')[:,:,1]
    s=rel('Spine')[:,:,1]
    # Aligned flexion and near-lateral flexion both need an approach ramp.
    body=np.stack((s,p,d,rel('Spine2')[:,:,2]),1)
    legs=[];g=[step((s[:,2]-.205)/.565),step((d[:,2]-.43)/.47)]
    for side in SIDES:
        u=-rel(side+'UpLeg')[:,:,1]
        f=rel(side+'UpLeg')[:,:,2]
        v=-rel(side+'Leg')[:,:,1]
        legs.append(np.stack((u,f*.68,v*.64),1))
        g.extend([step((u[:,1]+.55)/.82)*step((u[:,2]+.08)/.68),
            step((np.sum(u*d,axis=1)+.295)/.764)*step((u[:,2]+.22)/.6)])
    gate=1.-np.prod(1.-np.stack(g),0)
    x=[]
    for j,sgn in enumerate([1.,-1.]):
        val=np.concatenate([body,legs[j],legs[1-j]],1)*[sgn,1.,1.]
        x.append(val.reshape(len(m),-1))
    return np.stack(x,1),gate

def read(a,tag):
    return json.loads((W/'work'/tag/f'{a.who}-trunk.json').read_text())

def predict(x,gate,params):
    z=x-np.asarray(params['mean'])
    for k,w in enumerate(params['layers']):
        w=np.array(w)
        z=np.tanh(z@w[:,1:].T+w[:,0])
    z*=np.asarray(params['limit'])
    if params.get('settle'):
        from arm_local import evaluate
        for layer in params['settle']:
            z+=np.rad2deg(evaluate(x,gate,layer))
    q=z.mean(1)*gate[:,None]
    quiet=params.get('quiet',0.)
    if quiet:
        # Match authoring keys exactly near rest and taper small corrections.
        s2=(q*q).sum(1)
        q*=step((np.sqrt(s2)-.33*quiet)/(1.84*quiet))[:,None]
    return q

def derive(a,m,field):
    x,gate=inputs(a,m)
    o=read(a,field)if isinstance(field,str)else field
    q=predict(x,gate,o)
    return expand(q,o['release'])

def expand(q,c):
    return tuple(q.T)+(q[:,3]*c[0],q[:,3]*c[1],q[:,3]*c[2])
