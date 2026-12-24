"""Retest every same-leg edge/triangle pair touched by one or more patches.

Every earlier local contact endpoint is also included, even when unmodified.
An edge is tested against all triangles if it moved. All other edges are
tested against every moved triangle. There is no material distance cutoff.
"""
from astraleg_denseguard import *
from collections import Counter
import hashlib


def verify_hits(body,surfs,ids,m,w):
    points=body.pose(m,w)
    outputs=[]
    for pose in points:
        mesh=[np.column_stack(s.pairs(pose))for s in surfs]
        x=np.concatenate(mesh)
        raw=body.a.first[ids[x]]
        outputs.append(raw)
    return outputs


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def one(a,r,t,side,opt):
    y=a.p[:,1]
    high=a.hy-.103
    selected={}
    for group in opt.group:
        patch=inspect(a,side,group,opt.tag)
        if patch:selected[group]=patch
    if not selected:return
    if list(selected)==['Foot']:high=.274
    ids=np.flatnonzero(mask(a,side)&(y<high))
    lut,f=graph(a,ids)
    old=np.unique(np.concatenate([groups(t,side,g)[0]for g in selected]))
    known=np.unique(np.concatenate([groups(t,side,g)[1]for g in selected]))
    affected=np.unique(np.concatenate([a.welded[known],*(d['ix']for d in selected.values())]))
    assert lut[affected].min()>=0
    changed=np.isin(ids,affected)
    before=Live(a,ids)
    patches={}
    for group,d in selected.items():
        file=saved(opt.tag,a,side,group)
        apply_patch(a,file)
        patches[group]=dict(file=file.name,sha256=digest(file),vertices=len(d['ix']))
    actor=Quick(a,ids)
    surfaces=differential(a,ids,f,changed)
    total=len(r.store)
    film=opt.mode=='film'
    if film:
        M,F,L=take_data(a,'staged34')
        choices=np.arange(len(M))
        direct=choices
    elif opt.mode=='risk':
        risk=[np.unique(np.clip(old[:,None]+np.arange(-7,8)[None],0,total-1))]
        for g,d in selected.items():
            risk.append(stress(a,r,t,side,g,d,opt.count)[0])
        choices=np.unique(np.concatenate(risk))
        direct=old
    else:
        choices=np.arange(total)
        direct=np.unique(np.r_[old,choices[::253]])
    if opt.limit:choices=choices[:opt.limit]
    title=side+''.join(selected.keys())
    baseout=folder(opt.out or opt.tag,a.who)
    stem='legAstraDense'+title+opt.mode.capitalize()
    print(a.who,title,opt.mode,'poses',len(choices),'changed and earlier endpoints',changed.sum(),
          'of',len(ids),'faces',len(f),'changed edges/faces',len(surfaces[0].edges),len(surfaces[1].f),flush=True)
    def data(b):
        return (M[b],F[b])if film else motion(a,r,b)
    beg=time.monotonic()
    contacts={}
    bygroup={g:{}for g in selected}
    iv=[]
    frame=[]
    n_direct=0
    discrepancy=0.
    count_fast=0
    count_direct=0
    if opt.tree:
        from astraleg_densetree import counts as boxes
        def testmesh(s,q):
            return boxes(s,q)
    else:
        def testmesh(s,q):
            return s.count(q)
    def write(done):
        result=dict(base=TAG[a.who],actor=a.who,mode=opt.mode,side=side,source='staged34'if film else 'set100',
            groups=list(selected),patches=patches,vertices=len(ids),faces=len(f),changedAndPrior=int(changed.sum()),
            affectedEdges=len(surfaces[0].edges),affectedFaces=len(surfaces[1].f),samples=done,
            directProbes=n_direct,maxProbeDifferenceMm=round(float(discrepancy),7),contacts=contacts,
            countFast=count_fast,countVerified=count_direct,seconds=round(time.monotonic()-beg,3),
            method='Edges with an edited vertex or an original crossing endpoint against all local faces, plus every other edge against all corresponding faces. Fast CPU projection with production skin probes and hit rechecks.')
        (baseout/(stem+'.json')).write_text(json.dumps(result,indent=2))
        for name,hits in bygroup.items():
            out=baseout/f'legAstraDense{side}{name}Report.json'
            out.write_text(json.dumps(dict(samples=done,mode=opt.mode,contacts=hits),indent=2))
        if iv:
            np.savez_compressed(baseout/(stem+'.npz'),rows=np.concatenate(frame),iv=np.concatenate(iv))
        print(a.who,side,done,len(contacts),'hits',count_direct,'sec',result['seconds'],
              'probed',n_direct,'max mm',result['maxProbeDifferenceMm'],flush=True)
    for i in range(0,len(choices),opt.batch):
        batch=choices[i:i+opt.batch]
        m,w=data(batch)
        live=film or opt.reference
        q=actor.pose(m,w)if live else actor.fast(m,w)
        assert np.isfinite(q).all()
        counts=testmesh(surfaces[0],q)+testmesh(surfaces[1],q)
        if i==0 and opt.tree:
            t0=time.monotonic()
            plain=surfaces[0].count(q)+surfaces[1].count(q)
            t1=time.monotonic()
            alt=testmesh(surfaces[0],q)+testmesh(surfaces[1],q)
            t2=time.monotonic()
            assert np.array_equal(plain,alt)
            print('batch compare sec',round(t1-t0,3),round(t2-t1,3),flush=True)
        count_fast+=int(counts.sum())
        if live:
            n_direct+=len(batch)
        else:
            test=(counts>0)|np.isin(batch,direct)
            if test.any():
                g=actor.pose(m[test],w[test])
                n_direct+=len(g)
                discrepancy=max(discrepancy,float(np.max(abs(g-q[test]))*1.e3))
                assert discrepancy<.003
                counts[test]=surfaces[0].count(g)+surfaces[1].count(g)
        bad=np.flatnonzero(counts)
        count_direct+=int(counts.sum())
        if len(bad):
            src=verify_hits(before,surfaces,ids,m[bad],w[bad])
            dst=verify_hits(actor,surfaces,ids,m[bad],w[bad])
            for z,u,v in zip(bad,src,dst):
                row=int(batch[z])
                if not len(v):continue
                contact=dict(label=str(L[row])if film else r.name(row),before=len(u),after=len(v),
                    newPairs=len(set(map(tuple,v))-set(map(tuple,u))))
                contacts[row]=contact
                frame.append(np.full(len(v),row,int))
                iv.append(v)
                for name,d in selected.items():
                    if np.any(np.isin(v,d['rawIndex']))or len(selected)==1:bygroup[name][row]=contact
                if len(contacts)<12:print('crossing',row,contact,flush=True)
        if i and i%(opt.batch*100)==0:write(i+len(batch))
    write(len(choices))


if __name__=='__main__':
    parser=parse()
    parser.add_argument('tag')
    parser.add_argument('--out')
    parser.add_argument('--mode',choices=['risk','film','all'],default='risk')
    parser.add_argument('--count',type=int,default=135)
    parser.add_argument('--batch',type=int,default=64)
    parser.add_argument('--reference',action='store_true')
    parser.add_argument('--tree',action='store_true')
    parser.add_argument('--limit',type=int)
    opt=parser.parse_args()
    for who in opt.who:
        a,r=asset(who)
        t=table(who)
        for side in opt.side:one(a,r,t,side,opt)
        del a,r,t
        gc.collect()
