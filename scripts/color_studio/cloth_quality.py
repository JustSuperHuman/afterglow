"""Measure the moving inseam, thighs and waist independently of the arms."""
from quality_bank import *
from setlist import programs
import quality,gc

def classify_patch(a,q):
    x,y,z=(1000.*q).T
    y-=a.hy*1000.
    u=np.abs(x)
    g=np.zeros(len(x),'i')
    regions={
        'upperleg':(y>=-304.)&(y<-110.),
        'belt':(y>=-110.)&(y<69.),
        'flank':(y>=69.)&(y<344.),
        'seat':(z<0.)&(y>=-161.)&(y<14.),
        'seam':(u<78.)&(y>-226.)&(y<48.),
        'abdomen':(u<114.)&(y>=48.)&(z>0.)&(y<344.)
    }
    for i,mask in enumerate(regions.values()):g[mask]=i+1
    return g,list(regions)

def select(a):
    x,y,z=a.p.T
    mask=(a.first>=a.offsets[1])&(a.first<a.offsets[4])&(np.abs(x)<.318)&(y>a.hy-.31)&(y<a.hy+.35)
    e=a.edges[mask[a.edges].all(1)&(a.length>.00072)]
    f=a.f[mask[a.f].all(1)]
    ze,names=classify_patch(a,a.p[e].mean(1));zf,_=classify_patch(a,a.p[f].mean(1))
    p=a.p[f]
    area=np.linalg.norm(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=1)
    fm=(area>.47e-6)&(zf>0);em=ze>0
    ids=np.flatnonzero(mask)
    lut=np.zeros(len(x),int);lut[ids]=np.arange(len(ids))
    return ids,lut[e[em]],lut[f[fm]],ze[em],zf[fm],names,area[fm]

def study(a,tag,cap,alternate=False):
    quality.geometry=select
    if not alternate:
        L,M,C=motions(a,['stage120'])
        chosen={move.slug for move in programs[a.who]}|{'switch'}
        keep=np.array([s.split('/')[1] in chosen for s in L])
        a.m=M[keep];a.coefs=C[keep];a.labels=[s for s,k in zip(L,keep)if k]
        evaluate(a,tag+'-cloth-workout',bs=35)
    M,C,L=bank(a,cap)
    a.m=M;a.coefs=C;a.labels=list(L)
    evaluate(a,tag+'-cloth-'+cap,bs=35)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tags',nargs='+')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--cap',default='pathTrialJ')
    p.add_argument('--alt',action='store_true')
    opt=p.parse_args()
    torch.set_num_threads(4)
    for who in ([opt.who] if opt.who else PAIR):
        for tag in opt.tags:
            a=ready(who,tag)
            study(a,tag,opt.cap,opt.alt)
            del a
            gc.collect()
            torch.cuda.empty_cache()

