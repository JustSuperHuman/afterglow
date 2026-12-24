"""Release the unbaked upper-arm patches and an audit manifest as a separate merge term."""
from astraskin_upper_transition import *
import shutil
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read_result(path):
    with np.load(path)as data:return SimpleNamespace(**dict(data))
def detail(p,label):
    d=result(p,label);prefix=OUT/f'{p.name}-{label}'
    reopen=json.loads((OUT/f'{p.name}-{label}-reopen.json').read_text())
    sig=digest(d.source)
    assert sig==reopen['manifest']['sha256']
    assert reopen['rest']['zeroDefault']
    assert reopen['manifest']['names']==list(p.names)
    assert np.array_equal(np.load(d.source)['rawIndex'],p.raw[d.ids])
    assert np.array_equal(np.load(d.source)['ix'],p.ids[d.ids])
    assert len(d.d)==len(p.names)
    changed=np.zeros(p.n,bool);changed[d.ids]=np.max(abs(d.d),axis=(0,2))>0.
    baseline=int(len(p.rows))
    covered=int(changed[p.iv].any(1).sum())
    full=read_result(OUT/f'{p.name}-{label}-audit.npz')
    assert str(full.scope)=='subset'and np.array_equal(full.samples,np.arange(len(p.F)))
    priority=read_result(OUT/f'{p.name}-{label}-priority.npz')
    assert set(p.risk).issubset(priority.samples)
    assert set(special(p)).issubset(priority.samples)
    assert not len(priority.rows)and priority.stats[:,2].sum()==0
    assert full.stats[:,2].sum()==0,full.stats[:,2].sum()
    # The legacy cross-body stress clip is outside the staged exercise
    # list. Keep its counts visible and require a baseline check too.
    local=full.span<184.
    extras=(full.rows>=p.dense+p.staged)&(full.rows<p.hinge)
    assert not (~extras).any(),np.unique(full.rows[~extras])[:25]
    supplemental=None
    if extras.any():
        supplemental=json.loads((OUT/f'{p.name}-{label}-distant.json').read_text())
        assert not supplemental['new']and supplemental['after']<=supplemental['before']
        assert full.span.min()>=150.
    def portion(sel):
        s=full.stats[sel];counts=np.isin(full.rows,sel)
        m=sel[s[:,0].argmin()]
        return dict(poses=len(sel),localCuts=int((counts&local).sum()),distantCuts=int((counts&~local).sum()),negative=int(s[:,2].sum()),
                    weakest=int(m),source=source_name(p,m),minimumProjectedRatio=s[:,0].min(),minimumCosine=s[:,1].min())
    before=dict(reference='build190-set197-all197',localCuts=baseline,covered=covered,riskPoses=len(p.risk),
                minSpanMm=p.span.min(),maxSpanMm=p.span.max())
    after=dict(library=portion(np.arange(p.dense)),staged34=portion(p.film[:p.staged]),fashion148=portion(p.film[p.staged:]),
               hinge=portion(p.axis),priority=portion(special(p)),prioritySamples=len(priority.samples))
    for name in ('library','staged34','hinge'):
        assert not reopen[name]['afterNeg']
        assert not reopen[name]['afterCuts']
    result_data=dict(sha256=sig,side=p.side,controls=len(p.names),bound='arm influence above 0.115 and bind separation below 184 mm',
                    requestedRows=special(p).tolist(),denseBefore=before,tests=after,replay=reopen,auxiliary=supplemental)
    print(p.side,'dense',baseline,'to',after['library']['localCuts'],'negative',int(full.stats[:,2].sum()),
          'projection',round(float(full.stats[:,0].min()),5),'distant cuts',int((~local).sum()),
          'film mm',round(float(reopen['staged34']['peakMm']),5),flush=True)
    return d.source,result_data

def publish(source,label,commit):
    assert label.startswith('skinAstraUpper')
    summary=dict(actor=ACTOR,base='build190',equivalent='figure177 + skinAstraElbowBest, with subsequent knee updates',
                 bank='set197',term=label+'/@/*.npz',newShapes=0,newJoints=0,defaultAltered=False,
                 addressing='Original unbaked welded order (ix) with a.first[ix] (rawIndex). No geometry from a baked GLB.',
                 coverage='Changes to the cap, upper arm and moving axillary skin. Every changed edge and face against the proximal surface. Inter-arm and distal contacts are separate.',
                 sides={})
    pairs=[]
    for side in SIDES:
        p=upper(side,'set197',keys='all')
        u,stats=detail(p,source)
        summary['sides'][side]=stats
        v=W/label/p.actor/(label+'-'+side+'Cap.npz')
        pairs.append((u,v))
        del p
        gc.collect()
    if not commit:return
    for u,v in pairs:assert not v.exists()and u.is_file()
    for u,v in pairs:
        v.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(u,v)
        assert digest(v)==digest(u)
    (W/label/'summary.json').write_text(json.dumps(summary,indent=2,default=lambda x:x.tolist()))
    print('ready',W/label,flush=True)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('source')
    cli.add_argument('--label',default='skinAstraUpperBest')
    cli.add_argument('--commit',action='store_true')
    args=cli.parse_args()
    publish(args.source,args.label,args.commit)
