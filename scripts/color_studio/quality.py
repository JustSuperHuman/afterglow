"""Track stretch, foldovers and shading errors throughout the motion library.
All edge and triangle sets are frozen in bind space. One hit is one edge or face in one pose.
"""
import sys
import json
import numpy as np
import torch
from studio import W, PAIR, Model, Skin, tensor, to_np, unit, DEFAULT_DEVICE

def classify(a,points):
    x,y,z=points.T
    ax=np.abs(x)
    # Disjoint groups. Leave face, nail inserts, ribcage and tips out of the limb totals.
    zone=np.zeros(len(x),np.int32)
    bands={
        'shoulder': (ax>.097)&(ax<.346)&(y>a.hh-.223)&(y<a.hh+.109),
        'elbow': (ax>=.346)&(ax<a.elbow+.138)&(y>a.hh-.185),
        'wrist':(ax>=a.elbow+.138)&(ax<a.hand+.076)&(y>a.hh-.157),
        'fingers': (ax>=a.hand+.076)&(y>a.hh-.131),
        'hip':(y>a.hy-.22)&(y<a.hy+.136),
        'knee':(y>a.knee-.198)&(y<a.knee+.202),
        'ankle':(y>0)&(y<.173),
        'waist':(y>=a.hy+.136)&(y<a.hh-.226)&(ax<.2)
    }
    for i,b in enumerate(bands.values()):
        zone[b]=1+i
    return zone,list(bands)

def geometry(a):
    edge_mask=(a.length>=.0015)&(a.length<.04)
    e=a.edges[edge_mask]
    zone,names=classify(a,a.p[e].mean(1))
    e=e[zone>0]; zone=zone[zone>0]
    f=a.f
    p=a.p[f]
    a0=np.linalg.norm(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=1)
    zf,_=classify(a,p.mean(1))
    fm=(a0>2.5e-6)&(zf>0)
    used=np.unique(np.r_[e.reshape(-1),f[fm].reshape(-1)])
    vertices=np.zeros(len(a.p),int)
    vertices[used]=np.arange(len(used))
    return used,vertices[e],vertices[f[fm]],zone,zf[fm],names,a0[fm]

def evaluate(a,label,groups=None,bs=10):
    ids,edges,tri,ze,zf,names,area=geometry(a)
    skin=Skin(a,ids)
    print(a.who,label,len(a.m),'poses',len(ids),'vertices',flush=True)
    P=skin.p
    n=len(names)
    l,r=torch.as_tensor(edges.T.astype('int64'),device=DEFAULT_DEVICE)
    i,j,k=torch.as_tensor(tri.T.astype('int64'),device=DEFAULT_DEVICE)
    z_ef=torch.as_tensor(ze.astype('int64')-1,device=DEFAULT_DEVICE)
    z_tf=torch.as_tensor(zf.astype('int64')-1,device=DEFAULT_DEVICE)
    length=(P[l]-P[r]).norm(dim=-1)
    area=tensor(area)
    maxStretch=torch.ones(len(edges),device=DEFAULT_DEVICE)
    minStretch=maxStretch.clone()
    worstShape=torch.zeros(len(tri),device=DEFAULT_DEVICE)
    hits=torch.zeros((len(a.m),n,13),device=DEFAULT_DEVICE)
    for off in range(0,len(a.m),bs):
        sl=slice(off,off+bs)
        v,normal=skin.evaluate(a.m[sl],a.coefs[sl])
        ratio=(v[:,l]-v[:,r]).norm(dim=-1)/length
        maxStretch=torch.maximum(maxStretch,ratio.amax(0))
        minStretch=torch.minimum(minStretch,ratio.amin(0))
        p=v[:,i]
        q=torch.linalg.cross(v[:,j]-p,v[:,k]-p)
        t=q.norm(dim=-1)
        u=unit(normal[:,i]+normal[:,j]+normal[:,k])
        product=(q*u).sum(-1)
        cos=product/t.clamp_min(1.e-12)
        worstShape=torch.maximum(worstShape,1-cos.amin(0))
        ar=product/area
        loss=(ratio-1.3).clamp_min(0).square()+(.69-ratio).clamp_min(0).square()
        terms=[ratio>2,ratio<.35,loss,ratio,1-ratio,cos<0,cos<.7071,ar<.1,ar>2.8,(1-cos).clamp_min(0),ratio>1.65,ratio<.50, t/area<.1]
        for c,term in enumerate(terms):
            z=z_ef if c<5 or c in (10,11) else z_tf
            dest=hits[sl,:,c]
            if c in (3,4):
                dest.scatter_reduce_(1,z[None,:].expand(len(v),-1),term,reduce='amax')
            else:
                dest.scatter_add_(1,z[None,:].expand(len(v),-1),term.float())
    hits=to_np(hits)
    maxStretch,minStretch,worstShape=map(to_np,[maxStretch,minStretch,worstShape])
    result={}
    print('region    max    >2x    <.35    >1.65    <.50   reversed    badNormals   edge loss    area loss',flush=True)
    for k,name in enumerate(names):
        h=hits[:,k];s=h.sum(0,dtype=float)
        re=(ze==k+1);rf=(zf==k+1)
        vals={'peak':round(float(h[:,3].max()),4),'stretched':int(s[0]),'pinched':int(s[1]),'wide':int(s[10]),'tight':int(s[11]),
            'reversed':int(s[5]),'shading':int(s[6]),'elastic':round(s[2],3),'collapsed':int(s[12]), 'edges':int(re.sum()),'tri':int(rf.sum()),'over':int((maxStretch[re]>2).sum()),
            'under':int((minStretch[re]<.35).sum()),'normalLoss':round(s[9],4),'p999':round(float(np.percentile(maxStretch[re],99.9)),3)}
        result[name]=vals
        print(f'{name:<9}',*list(vals.values())[:9],flush=True)
        print('  worst',a.labels[h[:,3].argmax()],a.labels[h[:,0].argmax()],a.labels[h[:,5].argmax()],flush=True)
    dst=W/'metrics'/f'{a.who}-{label}'
    dst.with_suffix('.json').write_text(json.dumps(result,indent=2))
    np.savez(dst.with_suffix('.npz'),labels=a.labels,groups=names,hits=hits,stretch=maxStretch,pinch=minStretch,shading=worstShape)
    return result

if __name__=='__main__':
    for tag in sys.argv[1:] or ('baseline',):
        for who in PAIR:
            validation=tag.endswith('-valid')
            a=Model(who,tag.removesuffix('-valid')).load(validation).set_weights()
            evaluate(a,tag)
            del a
            torch.cuda.empty_cache()
