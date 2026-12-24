"""Describe individual rest triangles at the medial fold on the accepted M stack."""
from astrawaist_densebalance import *
import shutil
import hashlib
from studio import norm

torch.set_num_threads(2)
set_num_threads(2)

HOST='waistAstraDenseStack179'
MAIN='waistAstraDenseCrease178m'


def make_host(who):
    folder=W/'work'/HOST/who
    if (folder/'base.txt').exists():
        a=ready(who,MAIN)
        for item in (W/'work'/MAIN/who).glob('*.npz'):
            assert item.read_bytes()==(folder/item.name).read_bytes()
    else:a,folder=start(who,MAIN,HOST)
    packet=archive(folder/(MAIN+'-Crease.npz'))
    addon=[]
    sources=[W/'work'/'build190'/who/'04-knee-pressure.npz',
             W/'legAstraReachLateralCheck3'/who/'legAstraReachRightLateral.npz']
    sources+=sorted((W/'legAstraReachPressurePayload'/who).glob('legAstraReach*KneePressure.npz'))
    assert len(sources)==4
    for src in sources:
        f=folder/src.name
        d=archive(src)
        if len(d['ix']):assert np.array_equal(a.first[d['ix']],d['rawIndex'])
        shared=np.intersect1d(packet['ix'],d['ix'])
        if len(shared):
            assert src.name.endswith('KneePressure.npz') and not set(d['names']).intersection(packet['names'])
        if f.exists():assert f.read_bytes()==src.read_bytes()
        else:shutil.copyfile(src,f)
        addon.append(dict(file=src.relative_to(W).as_posix(),count=len(d['ix']),overlap=len(shared),
                     sha256=hashlib.sha256(src.read_bytes()).hexdigest()))
    path(who,'Stack179','base.json').write_text(json.dumps(dict(reference='figure177',main=MAIN,addons=addon),indent=2))


def accepted_patch(a,layer=MAIN):
    f=W/'work'/layer/a.who/(layer+'-Crease.npz')
    d=archive(f)
    assert np.array_equal(a.first[d['ix']],d['rawIndex'])
    return measure_patch(a,SimpleNamespace(ix=d['ix']),0.,False)


def empty():
    return SimpleNamespace(ix=np.empty(0,int),cols=np.empty(0,int),
                       p=np.zeros((0,0,3),'f'),n=np.zeros((0,0,3),'f'))


def residual(o):
    if o.prepare:make_host(o.who)
    a=ready(o.who,o.reference)
    r=Reader(a,o.timeline)
    p=accepted_patch(a)
    t=empty()
    cache=target_fields(a,p,t,True)
    d=archive(path(a.who,o.audit,'library-new.npz'))
    chosen=(d['stats'][:,2]>0)|(d['stats'][:,4]>0)
    rows=d['which'][chosen]
    if o.include:rows=np.union1d(rows,o.include)
    local_pose(a,p,cache,r,rows)
    E,b,c,ratio=[to_np(v) for v in measure(p,tensor(p.q),tensor(p.N))]
    ri,fi=np.where(((b<0.)|(ratio<.10))&p.ft)
    groups=[]
    for i in np.unique(fi):
        ix=p.ix[p.faces[i]]
        j=ri[fi==i]
        ctr=a.p[ix].mean(0)*1.e3
        reversed0=j[b[j,i]<0.]
        collapsed=j[ratio[j,i]<.10]
        rev=rows[reversed0]
        low=rows[collapsed]
        item=dict(index=int(i),vertices=ix.tolist(),raw=a.first[ix].tolist(),
                moving=p.active[p.faces[i]].tolist(),centroid=ctr.round(2).tolist(),
                restAreaMM2=round(float(.5*p.A[i]),5),minB=round(float(b[j,i].min()),5),
                minRelativeArea=round(float(ratio[j,i].min()),5),
                reversed=rev.tolist(),collapsed=low.tolist())
        groups.append(item)
        print('face',i,'rest',item['centroid'],'area',item['restAreaMM2'],
              'min',item['minB'],item['minRelativeArea'],'R',rev.tolist(),'C',low.tolist(),flush=True)
    print('total',len(groups),'faces',len(np.unique(ri)),'poses',len(ri),'events',
          int((b[ri,fi]<0).sum()),'reversed',int((ratio[ri,fi]<.1).sum()),'collapsed',flush=True)
    rec=[]
    for j,i in zip(ri,fi):
        ix=p.ix[p.faces[i]]
        cnt=p.q[j,p.faces[i]].mean(0)
        rec.append(dict(row=int(rows[j]),name=r.name(rows[j]),face=int(i),
                        posed=cnt.round(3).tolist(),projection=round(float(b[j,i]),6),
                        area=round(float(ratio[j,i]),6),cosine=round(float(c[j,i]),6),
                        areaMM2=round(float(.5*p.A[i]*ratio[j,i]),6)))
    where=path(a.who,o.tag,'triangles.json')
    where.write_text(json.dumps(dict(actor=a.who,source=o.reference,timeline=o.timeline,triangles=groups,records=rec),indent=2))
    print(where,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tag')
    ap.add_argument('--who',default='ms-color')
    ap.add_argument('--reference',default=HOST)
    ap.add_argument('--timeline',default='set178')
    ap.add_argument('--audit',default='Full178m')
    ap.add_argument('--prepare',action='store_true')
    ap.add_argument('--include',type=int,nargs='+')
    residual(ap.parse_args())
