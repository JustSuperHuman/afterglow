"""Time continuity through the highest-response stretches of the hallux field."""
from astraleg_densenormview import *
from astraleg_densenudge import mesh


def rotation(y):
    return np.rad2deg(2.*np.arcsin((np.linalg.norm(np.diff(y,axis=0),axis=2)*.5).clip(0.,1.)))


def run(a,r,opt,already=False):
    d=source(opt.tag,a.who)
    path=folder(opt.out,a.who)
    track=np.load(path/'legAstraDenseNormalGuard.npz')['set100'][0]
    selected=np.flatnonzero((track[:,16]<.16)|(track[:,13]>16.))
    rows=np.unique(np.clip(selected[:,None]+np.arange(-5,6),0,len(track)-1))
    ids=np.load(d)['ix']
    region=sparse_net(a,ids)[0]
    lut,f=graph(a,region)
    if not already:
        for p in folder('Final',a.who).glob('*.npz'):apply_patch(a,p)
    first=Live(a,region,True)
    old=a.morphs('NORMAL')[:,ids].copy()
    apply_patch(a,d)
    after=Live(a,region,True)
    a.morphs('NORMAL')[:,ids]=old
    m,w=motion(a,r,rows)
    p,n=local(a,m,*first.pose(m,w),'Left')
    q,g=local(a,m,*after.pose(m,w),'Left')
    assert np.array_equal(p,q)
    geom=mesh(p,f)[0][:,lut[ids]]
    n=n[:,lut[ids]];g=g[:,lut[ids]]
    seq=np.array([r.name(int(i)).rsplit('/',1)[0]for i in rows])
    valid=(np.diff(rows)==1)&(seq[:-1]==seq[1:])
    risk=track[rows,16]<.105
    t=rows[1:]
    curves=np.stack([rotation(z)for z in [n,g,geom]])
    residual=np.stack([rotation(y-geom)for y in [n,g]])
    report={}
    for label,mask0 in [('all',valid),('shortNormal',valid&(risk[1:]|risk[:-1])),
                         ('groove',valid&(t>=15095)&(t<=15122)),('extension',valid&(t>=17414)&(t<=17456))]:
        if not mask0.any():continue
        a0=curves[:,mask0]
        h0=residual[:,mask0]
        top=np.unravel_index(a0[1].argmax(),a0[1].shape)
        summary=dict(intervals=int(mask0.sum()),maxAngle=a0.max(axis=(1,2)).round(3).tolist(),
            p99=np.round(np.percentile(a0,99,axis=(1,2)),3).tolist(),
            mean=a0.mean(axis=(1,2)).round(4).tolist(),peakChanges=np.round(h0.max(axis=(1,2)),3).tolist(),
            maxRow=int(t[mask0][top[0]]),vertex=int(ids[top[1]]),
            worstDirections=np.round(a0[:,top[0],top[1]],3).tolist())
        report[label]=summary
        print(label,summary,flush=True)
    (path/'legAstraDenseTemporal.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='Optional/ForefootNormals')
    p.add_argument('--out',default='OptionalProof')
    opt=p.parse_args()
    a,r=asset('mr-color')
    run(a,r,opt)
