"""Immutable figure177 elbow bundle and audit report."""
from astraskin_elbow_current import *
import shutil

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def load_report(name):
    return json.loads((OUT/(name+'.json')).read_text())
def describe(q):
    return dict(count=len(q),negative=int(q[:,1].sum()),minProjected=q[:,0].min(),minCosine=q[:,3].min(),
                areaBelowTenPercent=int(q[:,2].sum()),minAreaRatio=q[:,4].min(),shortest=q[:,6].min(),longest=q[:,7].max())

def handoff_record(p,source,label):
    asset=from_patch(p,source)
    name=p.name+'-'+source
    motion=load_report(name+'-motion')
    direct=load_report(name+'-reopen')
    assert digest(asset.source)==motion['sha']==direct['manifest']['sha']
    audit=np.load(OUT/f'{p.name}-set181-{source}-health.npz')
    assert str(audit['mode'])=='full'
    assert np.array_equal(audit['samples'],np.arange(len(p.F)))
    z=audit['stats']
    assert not len(audit['rows'])
    assert int(z[:,1].sum())==0 and z[:,0].min()>.012,z[:,0].min()
    assert motion['controlCount']==13
    assert direct['rest']['zeroDefaultMm']==0. and direct['rest']['zeroDefaultNormal']==0.
    for key in ['staged34','library','hinge']:
        data=direct[key]
        assert data['after']==0 and data['newInv']==0
    stats=dict(library=describe(z[:p.dense]),staged34=describe(z[p.film[:p.staged]]),
               hinges=describe(z[p.axis]),deep=describe(z[p.hinge+151:p.hinge+159]),
               blockParty=describe(z[47889:47895]),hits=int(len(audit['rows'])))
    f=p.offset[asset.ids,0]
    report_data=dict(sha256=digest(asset.source),actor=p.actor,side=p.side,source=source,
                     indices='Unbaked figure177 welded ix and matching rawIndex from a.first[ix]',
                     offsetMm=[f.min(),f.max()],checks=stats,direct=direct,comparison=motion)
    print(p.name,'hits',len(audit['rows']),'inv',int(z[:,1].sum()),'low',round(float(z[:,0].min()),5),
          'staged',round(direct['staged34']['peakMm'],5),'hinge',round(motion['hingeDeep']['maxMm'],5),flush=True)
    dest=W/label/p.actor/(label+'-'+p.side+'Elbow.npz')
    return report_data,asset.source,dest

def publish(source,label,commit):
    assert label.startswith('skinAstraElbow')
    summary=dict(base='figure177',library='set181',terms=label+'/@/*.npz',actor=PAIR[0],controlsAdded=0,
                 bounds='Every changed edge and face against the same arm through 183 mm from the elbow. Projected area through 135 mm.',
                 sides={})
    copies=[]
    for side in SIDES:
        p=read(PAIR[0],side,'set181')
        d,u,v=handoff_record(p,source,label)
        summary['sides'][side]=d
        copies.append((u,v))
        del p
        gc.collect()
    if commit:
        for u,v in copies:assert not v.exists()and u.is_file()
        for u,v in copies:
            v.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(u,v)
            assert digest(v)==digest(u)
        (W/label/'summary.json').write_text(json.dumps(summary,indent=2,default=lambda x:x.tolist()))
        print('ready',W/label,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source')
    parser.add_argument('--label',default='skinAstraElbowBest')
    parser.add_argument('--commit',action='store_true')
    args=parser.parse_args()
    publish(args.source,args.label,args.commit)
