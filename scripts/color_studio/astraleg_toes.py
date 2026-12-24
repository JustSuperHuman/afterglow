"""Probe oblique toe flexion, including free motion outside the staged lifts."""
from astraleg_audit import *
from astraleg_views import gallery
from rig import control_names


def toe_cases(a,side,w):
    names=control_names(a,'Toes',side)
    v=w[:,[a.names.index(k)for k in names]]
    tilt=np.abs(v[:,1:3]).max(axis=1)
    rows=np.where(((tilt>.042)&(v[:,0]<-.35))|(tilt>.16)|(v[:,3]>.325))[0]
    return rows,v


def view(a,side,take,tag,m,w,labels):
    ids,f=region(a,'Foot',1 if side=='Left' else -1)
    surf=Surface(a.p[ids],f)
    skin=Skin(a,ids,normals=False)
    rows,coefs=toe_cases(a,side,w)
    raw=a.p[ids]*1.e3
    raw-=a.head(side+'ToeBase')*1.e3
    report={}
    for i in range(0,len(rows),48):
        r=rows[i:i+48]
        v=to_np(skin.evaluate(m[r],w[r],False)[0])*1000.
        hits=surf.count(v)
        for j in np.flatnonzero(hits):
            n=r[j]
            e,t=surf.pairs(v[j])
            p=(raw[e].mean(1))
            q=(raw[t].mean(1))
            ma=p[:,2]>q[:,2]
            near=np.where(ma[:,None],q,p)
            far=np.where(ma[:,None],p,q)
            span=np.linalg.norm(p-q,axis=1)
            location=np.r_[near.mean(0),far.mean(0)].round(1)
            print(a.who,side,n,labels[n],int(hits[j]),coefs[n].round(2),location,
                  'max span',round(float(span.max()),2),flush=True)
            report[labels[n]]=dict(row=int(n),count=int(hits[j]),maxSpan=float(span.max()),location=location.tolist())
    print('summary',a.who,side,len(report),'frames with contacts of',len(rows),flush=True)
    out=BASE/tag
    (out/f'{a.who}-{side}-oblique.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('tag')
    parser.add_argument('--who',choices=PAIR)
    parser.add_argument('--sides',nargs='+',choices=SIDES,default=SIDES)
    parser.add_argument('--extreme',action='store_true')
    opt=parser.parse_args()
    torch.set_num_threads(3)
    set_num_threads(3)
    for who in ([opt.who] if opt.who else PAIR):
        a=ready(who,SOURCES[who])
        m,w,labels=bank(a,'pathTrialJ')
        for side in opt.sides:
            load(a,opt.tag,side)
            view(a,side,'pathTrialJ',opt.tag,m,w,labels)
            if opt.extreme and side=='Left':
                gallery(a,side,BASE/opt.tag,False,['extreme'])
        del a,m,w
        gc.collect()
