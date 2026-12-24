"""Verify immutable copies for consolidate.py, and collect independent evidence."""
from astraskin_digit_finish import *
import shutil,hashlib

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def basics(x):
    y=x.reshape(-1,x.shape[-1])
    return dict(inverted=int(y[:,1].sum()),lowArea=int(y[:,2].sum()),projectedMin=y[:,0].min(),normalMin=y[:,3].min(),
                minLength=y[:,6].min(),maxLength=y[:,7].max(),smallEdges=int(y[:,8].sum()),
                longEdges=int(y[:,9].sum()),areaPenalty=y[:,10].astype(float).sum(),lengthPenalty=y[:,11].astype(float).sum())

def movement_steps(z,e,tag):
    spec=json.loads((W/'test'/tag/(z.actor+'-cycles.json')).read_text())
    start=np.r_[0,np.cumsum(spec['frames'])]
    assert start[-1]==z.dense
    prior=np.arange(z.dense)-1
    prior[start[:-1]]=start[1:]-1
    delta=SimpleNamespace(F=z.F[:z.dense]-z.F[prior])
    step=travel(delta,e.d)
    return dict(maxMm=step.max(),p99Mm=np.percentile(step,99),maxRow=int(step.argmax()),
                loopMaxMm=step[start[:-1]].max())

def audit(p,label):
    q=marked(p)
    e=packed(p,label)
    direct=json.loads((OUT/f'{p.name}-{label}-direct.json').read_text())
    assert direct['manifest']['sha']==digest(e.source)
    for kind in ('rest','staged34','fashion148','set150','set163'):
        d=direct[kind]
        assert d['after']==0 and d['afterFlips']==0 and d['finalProj']>.02,(kind,d)
        if kind=='rest':
            assert d['zeroDefaultsMm']==0. and d['zeroDefaultsNormal']==0.
            assert d['maxMm']<1.e-5 and d['normalChord']<1.e-6
        if kind in ('staged34','fashion148'):assert d['maxMm']<.03 and d['normalChord']<.01
    prior=np.load(OUT/f'{p.name}-base-raw.npz')['stats']
    if len(p.extra_rows):
        ex=np.load(OUT/f'{p.name}-long-base-raw.npz')['stats']
        prior=np.concatenate([prior,ex],1)
    joint,totals=np.unique(p.joint_names[p.j[e.ids,0]],return_counts=True)
    summary=dict(existing=direct['manifest']['controls'],responseKeys=len(e.d),vertices=len(e.ids),
                 moved=int(np.any(e.d!=0.,axis=(0,2)).sum()),keyDeltaMm=length(e.d).max(),keyNormal=length(e.dn).max(),
                 preexisting=basics(prior[:p.dense]),riskRows=len(q.risk),sourceCuts=len(q.iv),
                 boundMm=q.span.max(),dominantBones=dict(zip(joint.tolist(),totals.tolist())),
                 radialMm=length(p.b[e.ids]-1000.*p.pivot).min(),direct=direct)
    for tag in ['set150','set163']:
        z=marked(rebind(p,tag))
        prefix=f'{z.name}-{label}'
        suffix='-local'if tag=='set150'else''
        data=np.load(OUT/f'{prefix}{suffix}-scan.npz')
        assert np.array_equal(data['samples'],np.arange(len(z.F)))
        assert not len(data['iv']),data['iv'].shape
        assert np.array_equal(data['moved'],e.ids[np.any(e.d!=0.,axis=(0,2))])
        h=basics(data['stats'])
        assert h['inverted']==0 and h['normalMin']>.015 and h['projectedMin']>.02,h
        movement=travel(z,e.d)
        normals=travel(z,e.dn)
        assert movement.max()<.63 and normals.max()<.115
        two=movement[:p.dense]
        res=dict(bank=tag,frames=p.dense,staged34=p.staged,fashion148=len(z.F)-p.dense-p.staged,
                 cuts=int(len(data['iv'])),coverage=len(data['covered']),preskinMaxMm=two.max(),preskinMedianMm=np.median(two),
                 preskinP99Mm=np.percentile(two,99),peakMotion=int(two.argmax()),normalChord=normals.max(),
                 health=basics(data['stats'][:z.dense]),film=basics(data['stats'][z.dense:]))
        if tag=='set163':
            res['materialMotionSteps']=movement_steps(z,e,tag)
        ref=np.load(OUT/f'{prefix}-accelerated-before-scan.npz')
        test=np.load(OUT/f'{prefix}-accelerated-after-scan.npz')
        assert np.array_equal(ref['samples'],test['samples'])
        assert np.isin(q.risk,ref['samples']).all()and not len(test['rows'])
        res['pairedSamples']=len(ref['samples']);res['pairedBefore']=len(ref['rows']);res['pairedAfter']=len(test['rows'])
        summary[tag]=res
        print(p.name,tag,'cuts',len(data['iv']),'peak',round(float(two.max()),5),'proj',round(float(h['projectedMin']),4),
              'dot',round(float(h['normalMin']),4),'film',round(float(movement[p.dense:].max()),5),flush=True)
        del z
        gc.collect()
    return summary,e.source

def release(label,final,commit):
    assert label.startswith('skinAstraDigit')and final.startswith('skinAstraDigit')
    items={}
    copies=[]
    for actor in PAIR:
        ad=items[actor]={}
        for side in SIDES:
            p=read(actor,side)
            data,source=audit(p,label)
            target=W/final/actor/(final+'-'+side+'Digits.npz')
            data.update(file=target.relative_to(W).as_posix(),sha256=digest(source))
            copies.append((source,target))
            ad[side]=data
            del p
            gc.collect()
    if commit:
        folder=W/final
        for origin,dest in copies:
            assert origin.is_file()and not dest.exists()
        for origin,dest in copies:
            dest.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(origin,dest)
            assert digest(dest)==digest(origin)
        summary=dict(base='high152',indexSource="bend_view.ready(actor, 'high152')",
                     mapping='Unbaked welded ix with rawIndex equal to a.first[ix]',
                     evidence=label,parts=final+'/@/*.npz',
                     checks=['set150 exact local per modified pair','set163 all changed edge and face pairs through 20 mm span',
                             'staged34 and fashion148 original shape inputs','in-memory reopening through studio.Skin'],
                     actors=items)
        (folder/'summary.json').write_text(json.dumps(summary,indent=2,default=lambda x:x.tolist()))
        print('ready',folder,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('label')
    parser.add_argument('--final',default='skinAstraDigitBest')
    parser.add_argument('--commit',action='store_true')
    args=parser.parse_args()
    release(args.label,args.final,args.commit)
