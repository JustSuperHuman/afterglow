"""Recompute quality_bank's knee counters on joint19 plus the dynamic add-on."""
from astraleg_fold import *

def run(opt):
    a=ready(WHO,opt.src)
    e,f=freeze(a)
    labels,m,w=motions(a,['staged19'])
    ids=np.unique(np.r_[e.ravel(),f.ravel()])
    lut=mapping(ids,len(a.p))
    l,r=torch.from_numpy(lut[e].T)
    i,j,k=torch.from_numpy(lut[f].T)
    skin=Skin(a,ids)
    length=(skin.p[l]-skin.p[r]).norm(dim=-1)
    area=torch.linalg.cross(skin.p[j]-skin.p[i],skin.p[k]-skin.p[i]).norm(dim=-1)
    slugs=np.asarray([s.split('/')[1]for s in labels])
    result=dict(source=opt.src,frames=len(labels),edges=len(e),faces=len(f),clips={})
    total=Counter()
    for slug in np.unique(slugs):
        rows=np.where(slugs==slug)[0]
        counts=Counter()
        for offset in range(0,len(rows),16):
            jj=rows[offset:offset+16]
            v,n=skin.evaluate(m[jj],w[jj])
            ratio=(v[:,l]-v[:,r]).norm(dim=-1)/length
            cross=torch.linalg.cross(v[:,j]-v[:,i],v[:,k]-v[:,i])
            cos=(unit(cross)*unit(n[:,i]+n[:,j]+n[:,k])).sum(-1)
            strain=(ratio-1.3).relu().square()+(.69-ratio).relu().square()
            counts.update(pinched=int((ratio<.35).sum()),tight=int((ratio<.50).sum()),
                wide=int((ratio>1.65).sum()),stretched=int((ratio>2.).sum()),
                collapsed=int((cross.norm(dim=-1)/area<.1).sum()),shading=int((cos<.7071).sum()),
                reversed=int((cos<0.).sum()),elastic=float(strain.sum()))
            counts['peak']=max(counts['peak'],float(ratio.max()))
            counts['min']=min(counts.get('min',1.),float(ratio.min()))
        result['clips'][slug]=dict(counts)
        total['peak']=max(total['peak'],counts.pop('peak'))
        total['min']=min(total.get('min',1.),counts.pop('min'))
        total.update(counts)
    result['totals']=dict(total)
    print(len(labels),len(e),len(f),dict(total),flush=True)
    (BASE/opt.tag/'legAstraQuality.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--src',default='legAstraGlide1')
    opt=p.parse_args()
    torch.set_num_threads(3)
    run(opt)
