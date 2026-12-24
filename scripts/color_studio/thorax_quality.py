"""Local coverage, independently tabulated shading and strain for the torso."""
from quality_bank import *
import quality,sys,gc

def groups(a,x):
    # Use the raw reference position for each material element to keep the
    # same classification when the neutral pose has been changed.
    p=q=x*1000.
    u=np.abs(p[:,0]);t=1471.-p[:,1];z=p[:,2]
    zone=np.zeros(len(p),'i')
    areas={
       'deltoid':(u>185.)&(t<180.),
       'flank':(t>=106.)&(t<375.)&(u>=99.)&(z<71.),
       'axilla':(u>=172.)&(u<309.)&(t>33.)&(t<177.)&(z<99.)&(z>-81.),
       'blade':(z<-43.)&(t<144.)&(u<175.),
       'pec':(t>-7.)&(t<220.)&(u<=186.)&(z>=69.),
       'sternum':(t>11.)&(t<206.)&(u<39.)&(z>78.)
    }
    for i,mask in enumerate(areas.values()):zone[mask]=i+1
    return zone,list(areas)

def select(a):
    v=a.P0[a.first]
    x,y,z=v.T
    mask=(a.first>=a.offsets[1])&(a.first<a.offsets[4])&(np.abs(x)<.36)&(y>1.075)
    e=a.edges[mask[a.edges].all(1)&(a.length>.00072)]
    f=a.f[mask[a.f].all(1)]
    ze,names=groups(a,v[e].mean(1));zf,_=groups(a,v[f].mean(1))
    p=a.p[f]
    area=np.linalg.norm(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=1)
    fm=(area>.47e-6)&(zf>0);em=ze>0
    ids=np.flatnonzero(mask)
    lut=np.zeros(len(x),int);lut[ids]=np.arange(len(ids))
    return ids,lut[e[em]],lut[f[fm]],ze[em],zf[fm],names,area[fm]

def study(tags,cap='pathTrialJ',who='mr-color'):
    ref=Model(who,'exhibit',weld=False).P
    quality.geometry=select
    torch.set_num_threads(4)
    for tag in tags:
        a=ready(who,tag)
        a.P0=ref
        labels,m,w=motions(a,['stage120'])
        a.m=m;a.coefs=w;a.labels=labels
        evaluate(a,tag+'-upper-workout',bs=38)
        M,C,L=bank(a,cap)
        use=np.where([s.startswith(('test/holdout/','secondary/capture/','secondary/reaches/')) for s in L])[0]
        a.m=M[use];a.coefs=C[use];a.labels=[L[i]for i in use]
        evaluate(a,tag+'-upper-'+cap,bs=36)
        del a
        gc.collect()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tags',nargs='+')
    p.add_argument('--cap',default='pathTrialJ')
    p.add_argument('--who',default='mr-color')
    opt=p.parse_args()
    study(opt.tags,opt.cap,opt.who)

