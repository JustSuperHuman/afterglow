"""Check every affected face and normal against the exact Final surface."""
import astraleg_densenormview as view
from astraleg_densenormview import source
from astraleg_densenudge import *


def cells(a,r,body,new,grid,allcols,rows,m,w):
    v,R=body.pose(m,w,maps=True)
    q=v*1000.
    f=grid[2]
    g,h,i=f.T
    surface=norm(np.cross(q[:,h]-q[:,g],q[:,i]-q[:,g]))
    F=w[:,allcols]
    near=(np.linalg.norm(F[:,5:7],axis=1)<.18)&(F[:,3]<.12)&(abs(F[:,1])<.36)
    ordinary=near&(abs(F[:,0])<.6)&(abs(F[:,2])<.4)&(abs(F[:,4])<.55)
    def evaluate(block):
        coef=tensor(w[:,block.active])
        raw=block.normal+(coef@block.fields[1]).view(len(m),len(block.ids),3)
        posed=to_np(mul3(tensor(R),raw))
        return norm(posed),np.linalg.norm(posed,axis=2).min(1)
    n0,b0=evaluate(body)
    c0=cosine(n0,surface,f)
    result=[]
    for j,block in enumerate(new):
        n1,b1=evaluate(block)
        c1=cosine(n1,surface,f)
        angle=np.rad2deg(2*np.arcsin((.5*np.linalg.norm(n1-n0,axis=2)).clip(0.,1.)))
        result.append(np.stack([rows,near,ordinary,(c0<0).sum(1),(c1<0).sum(1),
            ((c1<0)&(c0>=0)).sum(1),(c0<.7071).sum(1),(c1<.7071).sum(1),
            ((c1<.7071)&(c0>=.7071)).sum(1),(1.-c0).sum(1),(1.-c1).sum(1),
            c0.min(1),c1.min(1),angle.max(1),angle.mean(1),b0,b1],axis=1))
    return np.stack(result)


def quantify(mat):
    v=mat.T
    rows=v[0].astype(int)
    out=dict(count=len(rows),rev=[int(k.sum())for k in v[3:5]],
        newReverse=int(v[5].sum()),shade=[int(k.sum())for k in v[6:8]],
        newShade=int(v[8].sum()),cosLoss=[round(float(k.sum()),3)for k in v[9:11]],
        worstCosine=[round(float(k.min()),5)for k in v[11:13]],
        peakDeg=round(float(v[13].max()),5),peakRow=int(rows[v[13].argmax()]),
        framePeakDegPercentiles=np.round(np.percentile(v[13],[50,95,99,99.9]),5).tolist(),
        meanDeg=round(float(v[14].mean()),5),
        minimumLength=[round(float(k.min()),5)for k in v[15:17]])
    out['newReverseRows']=rows[v[5]>0][:10].tolist()
    out['new45Rows']=rows[v[8]>0][:10].tolist()
    out['more45Rows']=rows[v[7]>v[6]][:10].tolist()
    out['peakChanges']=rows[np.argsort(-v[13])[:6]].tolist()
    out['higherLoss']=rows[np.argsort(v[9]-v[10])[:6]].tolist()
    return out


def run(a,r,opt):
    who=a.who
    d=inspect(a,'Left','Foot','Final')
    for file in folder('Final',who).glob('*.npz'):apply_patch(a,file)
    files=[source(x,who)for x in opt.trials]
    trial=[dict(np.load(p))for p in files]
    assert all(set(t)=={'ix','rawIndex','names','p','n'} and not np.any(t['p'])for t in trial)
    region=np.unique(np.concatenate([t['ix']for t in trial]))
    assert mask(a,'Left')[region].all()and a.p[region,1].max()<.109
    print('additional surface vertices',int((~np.isin(region,d['ix'])).sum()))
    grid=sparse_net(a,region)
    body=Live(a,grid[0],True)
    new=[]
    oldpos=a.morphs('POSITION')[:,grid[0]].copy()
    for file,t in zip(files,trial):
        sel=np.ix_([a.names.index(k)for k in t['names']],t['ix'])
        old=a.morphs('NORMAL')[sel].copy()
        apply_patch(a,file)
        new.append(Live(a,grid[0],True))
        assert np.array_equal(a.morphs('POSITION')[:,grid[0]],oldpos)
        assert np.array_equal(new[-1].active,body.active)
        assert torch.equal(new[-1].fields[0],body.fields[0])
        a.morphs('NORMAL')[sel]=old
    del oldpos
    stressrows=np.load(folder('Visible',who)/'legAstraDenseLeftVisibility.npz')['poses']
    metrics=[dict(label=k,changed=len(t['ix']),keys=t['names'].tolist(),positionChange=0.,
                  faces=len(grid[2]),region=len(grid[0]))for k,t in zip(opt.trials,trial)]
    track={}
    tick=time.monotonic()
    print('region',len(grid[0]),'active',len(region),'faces',len(grid[2]),'trials',len(files),flush=True)
    for name in ['stage','set100']:
        if name=='stage':
            M,W,L=take_data(a,'staged34')
            rows=np.arange(len(M))
        else:rows=stressrows if opt.short else np.arange(len(r.store))
        results=[]
        for j in range(0,len(rows),opt.batch):
            sl=slice(j,j+opt.batch)
            each=rows[sl]
            m,w=(M[sl],W[sl])if name=='stage'else motion(a,r,each)
            results.append(cells(a,r,body,new,grid,d['cols'],each,m,w))
            if j and j%(opt.batch*96)==0:print(name,j,'sec',round(time.monotonic()-tick,1),flush=True)
        track[name]=np.concatenate(results,axis=1)
        for result,key in zip(track[name],metrics):
            key[name]=quantify(result)
            if name=='stage':key['peakStage']=str(L[key[name]['peakRow']])
            else:
                key['stress']=quantify(result[np.isin(rows,stressrows)])
                key['focus']=quantify(result[np.isin(rows,[15100,15101,15102,15103])])
                if not opt.short:
                    key['ordinary']=quantify(result[result[:,2]!=0])
                    key['near']=quantify(result[result[:,1]!=0])
            report=key[name]
            print(name,key['label'],'reverse',report['rev'],'new',report['newReverse'],'shade',report['shade'],
                'new',report['newShade'],'loss',report['cosLoss'],'peak',report['peakDeg'],report['peakRow'],
                'p50-95-99',report['framePeakDegPercentiles'],'new45Rows',report['new45Rows'],flush=True)
            if name=='set100'and not opt.short:print('ordinary',key['ordinary'],flush=True)
    path=folder(opt.out,who)
    np.savez_compressed(path/'legAstraDenseNormalGuard.npz',**track,trials=opt.trials)
    (path/'legAstraDenseNormalGuard.json').write_text(json.dumps(metrics,indent=2))
    print('guard complete',round(time.monotonic()-tick,2),'s',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('trials',nargs='+')
    p.add_argument('--out',default='NormalBQC')
    p.add_argument('--batch',type=int,default=156)
    p.add_argument('--short',action='store_true')
    p.add_argument('--sheet',action='store_true')
    p.add_argument('--only-sheet',action='store_true')
    p.add_argument('--name',default='Compare')
    p.add_argument('--px',type=int,default=232)
    p.add_argument('--aa',type=int,default=1)
    p.add_argument('--width',type=float,default=55.)
    p.add_argument('--rows',type=int,nargs='+',default=[15101,15102,15107,17451,18091])
    p.add_argument('--labels',nargs='+')
    p.add_argument('--medial',action='store_true')
    p.add_argument('--review',action='store_true')
    opt=p.parse_args()
    a,r=asset('mr-color')
    if not opt.only_sheet:run(a,r,opt)
    if opt.sheet or opt.only_sheet:view.run(a,r,opt,already=not opt.only_sheet)
    if opt.review:
        import astraleg_densenormtime as temporal
        import astraleg_densefootresidual as residual
        opt.tag=opt.trials[0]
        temporal.run(a,r,opt,already=True)
        residual.proof(a,r,opt.tag,opt.out,already=True)
