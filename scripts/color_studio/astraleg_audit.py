"""Compare a leg sculpt against its source on the shared trial and exercise banks.

The intersection volume is defined by the original mesh and excludes detached
nail plates, exactly as in surface_test.region. The floor test additionally
uses both feet including the nails and checks the designated support points.
"""
from astraleg_views import (argparse, BASE, CAP, PAIR, SIDES, SOURCES, W, Skin,
                            clips, gc, np, ready, to_np, torch)
from studio import step
from fit import apply_patch
from surface_test import region
from pose_bank import bank
from collision import Surface,set_num_threads
from barrier import record
from grounded import support
from collections import Counter
import time
import json


def load(a,tag,side):
    if tag=='legAstraBase':return None
    part=f'legAstra-{side}.npz'
    file=BASE/tag/a.who/part
    if not file.is_file():file=W/'work'/tag/a.who/part
    assert file.exists(),file
    with np.load(file) as raw:
        delta={key:raw[key] for key in raw.files}
    apply_patch(a,file)
    return delta


def captures(a,take):
    if take in ('stage120','formMr7','active'):
        C=[*clips(a,None if take=='active' else take)]
        m=np.concatenate([v[1] for v in C])
        w=np.concatenate([v[2] for v in C])
        labels=[f'{take}/{slug}/{i}' for slug,M,Wt in C for i in range(len(M))]
        return m,w,labels
    assert (W/'perform'/'battery'/take/(a.who+'-long.npz')).is_file()
    return bank(a,take)


def audit(a,side,region_name,m,w,labels,opt):
    sign=1 if side=='Left' else -1
    if region_name=='Shaft':
        original=a._original[a.first] if hasattr(a,'_original') else a.p
        mask=((original[:,0]*sign>.001)&(original[:,1]>.11)&(original[:,1]<a.knee-.092)
              &(a.first>=a.offsets[1])&(a.first<a.offsets[4]))
        ids=np.flatnonzero(mask)
        lut=np.full(len(mask),-1);lut[ids]=np.arange(len(ids))
        f=lut[a.f[mask[a.f].all(1)]]
    else:
        ids,f=region(a,region_name,sign)
    surf=Surface(a.p[ids],f)
    actor=Skin(a,ids,normals=False)
    ix=np.arange(opt.offset,len(m),opt.step)
    if opt.limit:ix=ix[:opt.limit]
    tic=time.monotonic()
    contacts={}
    for j in range(0,len(ix),64):
        rows=ix[j:j+64]
        q=to_np(actor.evaluate(m[rows],w[rows],False)[0])*1000.
        assert np.isfinite(q).all()
        count,pairs=record(q,surf.edges,surf.f,surf.nodes,1700)
        for k in np.flatnonzero(count):
            ix_e,ix_f=pairs[k,:count[k]].T
            ed,tr=surf.edges[ix_e],surf.f[ix_f]
            if count[k]>1700:ed,tr=surf.pairs(q[k])
            assert len(ed)==count[k]
            pts=a.p[ids[ed]]*1000.
            tri=a.p[ids[tr]]*1000.
            sep=np.linalg.norm(pts[:,:,None]-tri[:,None],axis=-1).min((1,2))
            label=labels[rows[k]]
            contacts[label]=dict(row=int(rows[k]),count=int(count[k]),
                                 maxSpan=round(float(sep.max()),3),
                                 location=np.mean(pts,(0,1)).round(2).tolist())
        if j and j%4096==0:
            print(a.who,side,region_name,j,len(ix),'hits',len(contacts),
                  'sec',round(time.monotonic()-tic,1),flush=True)
    result=dict(samples=len(ix),vertices=len(ids),faces=len(f),
        frames=len(contacts),intersections=sum(r['count'] for r in contacts.values()),
        seconds=round(time.monotonic()-tic,3),contacts=contacts)
    print(a.who,side,region_name,{k:v for k,v in result.items() if k!='contacts'},
          list(contacts.items())[:2],flush=True)
    return result


def supports(a,side):
    sign=1 if side=='Left' else -1
    ids=np.flatnonzero((a.p[:,0]*sign>0)&(a.p[:,1]<.105))
    pts=a.p[ids]
    z=pts[:,2]
    toe=a.head(side+'ToeBase')[2]
    ankle=a.head(side+'Foot')[2]
    use=(pts[:,1]<.052)&(a.first[ids]<a.offsets[4])
    zones={'all':np.ones(len(pts),bool),'heel':use&(z<ankle+.022),
           'ball':use&(z>toe-.036)&(z<toe+.026),'tips':use&(z>=toe+.026)}
    return ids,zones


def rendered(skin,m,w):
    frames=[]
    for j in range(0,len(m),26):
        q=skin.evaluate(m[j:j+26],w[j:j+26],False)[0]
        frames.append(to_np(q))
    return np.concatenate(frames).astype(float)


def floor_test(a,old,side,take):
    ids,zones,before=old
    new=Skin(a,ids,normals=False)
    results={}
    for slug,m,w in clips(a,take):
        a0=rendered(before,m,w)
        a1=rendered(new,m,w)
        dz=np.linalg.norm(a1-a0,axis=2)*1000.
        active=dz.max(0)>1.e-5
        row=dict(poses=len(m),moved=int(active.sum()),
            maxShift=float(dz.max()),
            minChangedHeight=float(a1[:,active,1].min()*1.e3) if active.any() else None)
        for zone,use in zones.items():
            d0=a0[:,use]
            d1=a1[:,use]
            h=d0[:,:,1].min(1)*1000.
            k=d1[:,:,1].min(1)*1000.
            g=d0[:,:,1].min(0)<.002
            pressure=float(dz[:,use][:,g].max()) if g.any() else 0.
            change=np.linalg.norm(support(d0)-support(d1),axis=1)*1.e3
            row[zone]=dict(beforeMin=float(h.min()),afterMin=float(k.min()),
                           maxDepthChange=float(abs(k-h).max()),
                           maxSupportChange=float(change.max()),
                           pressurePointShift=pressure,pressurePoints=int(g.sum()))
        results[slug]=row
        print(a.who,take,side,slug,'minimum floor',round(row['all']['afterMin'],4),
              'support delta mm',round(max(row[z]['maxSupportChange'] for z in zones),6),
              'loaded points delta mm',round(row['all']['pressurePointShift'],5),flush=True)
    return results


def run(opt):
    set_num_threads(opt.threads)
    torch.set_num_threads(opt.threads)
    if opt.proportion:
        from astraleg_compare import TARGET as sources
    else:sources=SOURCES
    target=BASE/opt.tag
    target.mkdir(exist_ok=True,parents=True)
    for who in ([opt.who] if opt.who else PAIR):
        a=ready(who,sources[who])
        for side in opt.sides:
            if opt.floor:
                ix,zones=supports(a,side)
                old=ix,zones,Skin(a,ix,normals=False)
            load(a,opt.tag,side)
            if opt.floor:
                takes=sorted(set(['stage120',CAP[who]]))
                results={t:floor_test(a,old,side,t) for t in takes}
                (target/f'{who}-{side}-floor.json').write_text(json.dumps(results,indent=2))
                del old
        for take in opt.takes:
            if take=='formMr7' and who==PAIR[1]:continue
            m,w,labels=captures(a,take)
            for group in opt.groups:
                for side in opt.sides:
                    result=audit(a,side,group,m,w,labels,opt)
                    part=f'-s{opt.step}-{opt.offset}-{opt.limit or 0}' if opt.step!=1 or opt.limit or opt.offset else ''
                    name=f'{who}-{take}-{side}{group}{part}.json'
                    (target/name).write_text(json.dumps(result,indent=2))
            del m,w,labels
        del a
        gc.collect()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--sides',nargs='+',choices=SIDES,default=SIDES)
    p.add_argument('--takes',nargs='*',default=['active'])
    p.add_argument('--groups',nargs='+',default=['Knee','Foot'])
    p.add_argument('--step',type=int,default=1)
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--limit',type=int)
    p.add_argument('--floor',action='store_true')
    p.add_argument('--proportion',action='store_true')
    p.add_argument('--threads',type=int,default=3,choices=[1,2,3])
    run(p.parse_args())
