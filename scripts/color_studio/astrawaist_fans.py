"""Audit individual material fans, retaining even submillimetre faces.

The standard cloth test ignores triangles smaller than 0.235 mm^2 in bind
space. Check every changed fan, including the small navel ring and folded
hem seams, and distinguish normal disagreement from a true material cut.
"""
import argparse
import gc
import json

import numpy as np
import torch

from astrawaist_flow import (PAIR,W,Skin,apply_patch,boundary,dot,indices,
                            poses,to_np,unit)
from bend_view import ready


def examine(a,faces,m,w,l):
    ids,inv=np.unique(faces,return_inverse=True)
    adj=inv.reshape(-1,3)
    i,j,k=indices(adj.T)
    skin=Skin(a,ids)
    p=skin.p*1e3
    area=torch.linalg.cross(p[j]-p[i],p[k]-p[i]).norm(dim=1)
    ref=area.clamp_min(1.e-7)
    cohorts=[('library',0,5503),('stage120',5503,6223)]
    if len(l)>6223:cohorts.append(('formMr7',6223,len(l)))
    tiny=(area<=.47)
    result=dict(faces=len(faces),tiny=int(tiny.sum()),zeroBind=int((area<=1.e-7).sum()),
                minDoubleAreaMM2=float(area.min()))
    for name,lo,hi in cohorts:
        assert name=='library' or all(row.startswith(name+'/') for row in l[lo:hi])
        worst=[]
        weak=[]
        counts=torch.zeros((3,len(faces)),dtype=torch.int32,device=p.device)
        for t in range(lo,hi,40):
            sub=slice(t,min(hi,t+40))
            q,n=skin.evaluate(m[sub],w[sub])
            q=q*1e3
            v=torch.linalg.cross(q[:,j]-q[:,i],q[:,k]-q[:,i])
            magnitude=v.norm(dim=-1)
            proj=dot(v,unit(n[:,i]+n[:,j]+n[:,k]))
            cosine=proj/magnitude.clamp_min(1.e-7)
            ratio=proj/ref
            counts+=torch.stack([(proj<0.).sum(0),(ratio<.13).sum(0),(magnitude<ref*.10).sum(0)]).int()
            worst.append(cosine.min(0).values)
            weak.append(ratio.min(0).values)
        min_cos=to_np(torch.stack(worst).min(0).values)
        min_ratio=to_np(torch.stack(weak).min(0).values)
        count=to_np(counts)
        rot=np.flatnonzero(count[0])
        zones=faces[rot]
        ctr=a.p[zones].mean(1)
        data=dict(frames=hi-lo,events=count.sum(1).tolist(),
                  tinyEvents=to_np(counts[:,tiny].sum(1)).tolist(),badFaces=len(rot),
                  minCos=float(min_cos.min()),minProjected=float(min_ratio.min()),
                  flips=[dict(raw=a.first[f].tolist(),mm=(x*1000.).round(2).tolist(),
                        n=int(count[0,h]),cos=round(float(min_cos[h]),5))
                        for h,f,x in zip(rot,zones,ctr)][:30])
        print(a.who,name,'flip/projected/collapsed',data['events'],'micro',data['tinyEvents'],
              'minimum',round(data['minCos'],4),round(data['minProjected'],4),flush=True)
        result[name]=data
    return result


def check(who,tag):
    key=W/'metrics'/f'{tag}-{who}'
    info=json.loads((W/'metrics'/f'{tag}-{who}-merged.json').read_text())
    a=ready(who,info['parent'])
    path=W/'work'/tag/who/(tag+'-Waist.npz')
    with np.load(path)as d:
        ids=d['ix']
        assert np.array_equal(a.first[ids],d['rawIndex'])
    touch=np.zeros(len(a.p),bool)
    touch[ids]=True
    faces=a.f[touch[a.f].any(1)]
    m,w,l=poses(a)
    m=a.canonical(m.astype(float),'Hips').astype('f')
    output={}
    for current in ['parent','joined']:
        if current=='joined':
            apply_patch(a,path)
            # Match the sparse storage of response fields at bake time.
            for kind,eps in [('POSITION',2.e-7),('NORMAL',.00012)]:
                values=a.morphs(kind)
                for h,name in enumerate(a.names):
                    if name.startswith(('Bend','ArmPose','Response')):
                        v=values[h]
                        v[np.abs(v).max(1)<eps]=0.
        print(who,current,'faces',len(faces),flush=True)
        output[current]=examine(a,faces,m,w,l)
        gc.collect()
        torch.cuda.empty_cache()
    (W/'metrics'/f'{tag}-{who}-fans.json').write_text(json.dumps(output,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tag')
    ap.add_argument('--who',choices=PAIR)
    opt=ap.parse_args()
    assert opt.tag.startswith('waistAstra')
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.176)
    for who in ([opt.who]if opt.who else PAIR):
        check(who,opt.tag)
        gc.collect()
        torch.cuda.empty_cache()
