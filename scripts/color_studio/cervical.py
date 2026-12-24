"""Cervical strain compensation driven by relative head and neck rotations."""
from critical import train,probe
from strain import *
from smooth_light import solve as normals
from types import SimpleNamespace
import json

def solve(a,p,M,X,L,cut,opt,folder):
    if opt.polish:
        p.names=[n for n in a.names if n.startswith('ResponseCervical')]
        assert len(p.names)
        # Local inverse skinning for simultaneous shrug, turn and flexion.
        from critical import restrict
        import copy
        for stage in range(opt.polish):
            t=copy.deepcopy(p, {id(a): a})
            t.names+=[r['shape'] for r in a.features if r['joint'] in ('LeftArm','LeftShoulder','RightArm','RightShoulder') and 'Shoulder' in r['shape'] and not 'gate' in r]
            t.cols=[a.names.index(n) for n in t.names]
            rows,hot=probe(a,t,opt,M,complete_weights(a,M,X),cut)
            if not len(rows):break
            restrict(t,hot,opt)
            coeff=complete_weights(a,M,X)
            F=coeff[:,t.cols]
            sel=np.unique(np.r_[rows,diverse(F[:cut],opt.anchor),diverse(F,opt.free)])
            d=train(a,t,M,coeff,cut,sel,opt)
            torch.cuda.empty_cache()
            ids=np.unique(np.r_[sel,diverse(F,114)])
            n=normal(a,t.ix,t.faces,M[ids],coeff[ids],F[ids],d,np.where(ids<cut,2.47,1.))
            path=folder/(opt.dest+'-Polish'+str(stage)+'.npz')
            np.savez(path,ix=t.ix,rawIndex=a.first[t.ix],names=t.names,p=d*.001,n=n)
            apply_patch(a,path)
            torch.cuda.empty_cache()
        return
    descriptors=[dict(shape=f'ResponseCervical{joint}{u}{v}',joint=joint,axis=u,to=v)
        for joint in ('Neck','Head') for u in range(3) for v in range(3)]
    p.names=[r['shape'] for r in descriptors]
    path=folder/('01-'+opt.dest+'-Cervical.npz')
    empty=np.zeros((len(p.names),0,3),'f')
    common=dict(descriptors=json.dumps(descriptors),names=p.names)
    np.savez(path,**common,ix=np.array([],int),p=empty,n=empty)
    apply_patch(a,path)
    w=complete_weights(a,M,X)
    p.cols=[a.names.index(n) for n in p.names]
    Z=w[:,p.cols]
    d=np.zeros((len(p.names),p.n,3),'f')
    common.update(ix=p.ix,rawIndex=a.first[p.ix])
    for j in range(opt.passes):
        danger,_=probe(a,p,opt,M,w,cut)
        rows=np.unique(np.r_[danger,diverse(Z[:cut],opt.anchor),diverse(Z,opt.free)])
        u=train(a,p,M,w,cut,rows,opt)
        d+=u
        a.morphs('POSITION')[np.ix_(p.cols,p.ix)]+=u*.001
        torch.cuda.empty_cache()
    if opt.shade>0:
        sel=np.unique(np.r_[rows,diverse(Z[:cut],49),diverse(Z,131)])
        dn=normals(a,p,M,w,sel,np.where(sel<cut,2.6,1.),SimpleNamespace(rounds=5,ridge=.097))*opt.shade
        a.morphs('NORMAL')[np.ix_(p.cols,p.ix)]+=dn
    else:dn=np.zeros_like(d)
    np.savez(path,**common,p=d*.001,n=dn)
    print('shapes',len(a.names),p.n,'max norm coeff',np.max(np.linalg.norm(d,axis=-1)),flush=True)
