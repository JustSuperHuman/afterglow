"""Intersection and deformation audit over the same ordered bank on both sides."""
from clearance import *
from bend_view import ready
import json
from collections import Counter

def audit(a,tag,cap,groups,sides,skip=1,inputs=None,fast=False):
    m,w,labels=bank(a,cap) if inputs is None else inputs
    keys=np.arange(0,len(m),skip)
    m,w=m[keys],w[keys]
    labels=[labels[i]for i in keys]
    report={'poses':len(keys),'breakdown':dict(Counter(l.rsplit('/',1)[0]for l in labels)),'areas':{}}
    where=W/'metrics'/f'{a.who}-{tag}-{cap}-study-{groups[0]}-{sides[0]}-{skip}.json'
    for group in groups:
        for side in (['']if group in ('Hip','Waist')else sides):
            t=time.monotonic()
            ids,f=region(a,group,1 if side=='Left'else -1)
            surf=Surface(a.p[ids],f)
            if fast:
                from gpu_crossings import FastSurface
                auditor=FastSurface(surf)
                skin=Skin(a,ids,normals=False)
                rid=[];pairs=[]
                for start in range(0,len(m),48):
                    s=slice(start,start+48)
                    q=skin.evaluate(m[s],w[s],False)[0]*1000.
                    if not bool(torch.isfinite(q).all()):raise ValueError('invalid coordinates')
                    c,data=auditor.record(q,96)
                    for j in np.flatnonzero(c):
                        e,fidx=data[j,:c[j]].T
                        rid.extend([start+j]*int(c[j]))
                        pairs.append(np.c_[surf.edges[e],surf.f[fidx]])
                row=np.array(rid,dtype=int)
                iv=np.concatenate(pairs) if pairs else np.empty((0,5),int)
                del skin,auditor
            else:
                q=tests(a,None,m,w,ids)
                assert np.isfinite(q).all()
                row,iv=scan(q,surf,np.arange(len(m)))
            describe(a.who+' '+side+group,row,labels)
            hits={}
            if len(row):
                dist=np.linalg.norm(a.p[ids[iv[:,:2,None]]]-a.p[ids[iv[:,None,2:]]],axis=-1)*1.e3
                bend=a.analyze(m,side)[group.lower()] if group in ['Elbow','Knee'] else np.zeros(len(m))
                for r in np.unique(row):
                    i=row==r
                    hits[labels[r]]=dict(row=int(keys[r]),count=int(i.sum()),span=round(float(np.max(dist[i].min((1,2)))),2),angle=round(float(bend[r]),3))
                print('peak',sorted(hits.items(),key=lambda v:-v[1]['count'])[:3],flush=True)
            report['areas'][side+group]=dict(vertices=len(ids),faces=len(f),frames=len(hits),total=len(row),contacts=hits)
            where.write_text(json.dumps(report,indent=2))
            print('timing',round(time.monotonic()-t,2),'s',flush=True)
            del q,surf

if __name__=='__main__':
    torch.set_num_threads(4)
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('movie')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--groups',nargs='+',default=['Elbow','Knee'])
    p.add_argument('--sides',nargs='+',default=SIDES)
    p.add_argument('--skip',type=int,default=1)
    p.add_argument('--threads',type=int,default=12)
    p.add_argument('--fast',action='store_true')
    opt=p.parse_args()
    set_num_threads(opt.threads)
    for who in ([opt.who] if opt.who else PAIR):
        a=ready(who,opt.tag)
        audit(a,opt.tag,opt.movie,opt.groups,opt.sides,opt.skip,fast=opt.fast)
        del a
