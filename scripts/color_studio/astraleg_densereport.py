"""Collect matched direct-take metrics and full-clock differential checks."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np

WORK=Path(__file__).resolve().parents[2]/'artifacts'/'color-refine'


def source(root,name,who):
    return root/('legAstraDense'+name)/who


def read(path):
    return json.loads(path.read_text())


def report(who,opt):
    assets=source(WORK,opt.tag,who)
    guard=source(WORK,opt.proof,who)
    shot=source(WORK,opt.film,who)
    sweep=source(WORK,opt.scan,who)
    groups={}
    pairs={}
    checks={}
    for side in ('Left','Right'):
        names=[]
        for group in ('Foot','Knee'):
            part=side+group
            stem='legAstraDense'+part
            file=assets/(stem+'.npz')
            if not file.exists():continue
            names.append(group)
            test=read(guard/(stem+'Guard.json'))
            with np.load(file)as d:
                assert set(d.files)=={'ix','rawIndex','names','p','n'}
                assert np.isfinite(d['p']).all() and np.isfinite(d['n']).all()
                assert np.array_equal(d['names'],np.asarray(test['keys']))
                assert len(d['ix'])==test['changed']
                for v in d['rawIndex']:pairs[int(v)]=pairs.get(int(v),0)+1
            data=dict(file=file.name,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                      vertices=test['changed'],shot=test['shot'],extremes=test['extremes'])
            if 'floor'in test:data['floor']=test['floor']
            groups[part]=data
        key=side+''.join(names)
        checks[side]={}
        for kind,src,n in [('Film',shot,840),('All',sweep,66106)]:
            file=src/('legAstraDense'+key+kind+'.json')
            if not file.exists()and opt.partial:continue
            test=read(file)
            if not opt.partial:assert test['samples']==n
            for group,patch in test['patches'].items():
                assert patch['sha256']==groups[side+group]['sha256']
            checks[side][kind]=test
    assert groups
    return dict(groups=groups,rawVertices=len(pairs),overlap=sum(v>1 for v in pairs.values()),checks=checks)


def table(who,data):
    shared='No vertex receives two edits.'if not data['overlap']else f"{data['overlap']} vertices are shared across regions."
    lines=['## '+who,'',f"The payloads touch {data['rawVertices']:,} welded body vertices. "+shared,'',
        '| Region | Vertices | Maximum shot shift in mm | Maximum normal shift in degrees | New shot stretch, fold or shading flags |',
        '| --- | --- | --- | --- | --- |']
    for part,g in data['groups'].items():
        test=g['shot']
        keys=['short','long','reverse','shading','collapse']
        assert not sum(test['before'][k]for k in keys)
        count=sum(test['after'][k]for k in keys)
        lines.append(f"| {part} | {g['vertices']} | {test['peakMm']:.6f} | {test['peakNormalDeg']:.4f} | {count} |")
    floors=[q for g in data['groups'].values()for q in g.get('floor',{}).values()]
    if floors:
        contact=max(s['changeMm']for s in floors)
        support=max(s[k+'Mm']for s in floors for k in ('heel','ball','tips'))
        low=min(s['closestEditAboveLowMm']for s in floors)
        low_text='The sole minimum stayed fixed.' if contact==0. else f'The largest change in sole height was {contact:.7f} mm.'
        lines+=['',low_text+f' The largest change in weighted heel, ball or toe support was {support:.7f} mm. The lowest edited sole point remained at least {low:.4f} mm above the loaded minimum.']
    lines+=['','| Side | Take | Poses | Verified crossings | Direct skin probes | Largest projection difference in mm |',
        '| --- | --- | --- | --- | --- | --- |']
    for side,d in data['checks'].items():
        for kind,t in d.items():
            lines.append(f"| {side} | {t['source']} | {t['samples']} | {t['countVerified']} | {t['directProbes']} | {t['maxProbeDifferenceMm']:.7f} |")
    lines+=['','The following stress tests deliberately include difficult poses and neighboring frames. Counts refer to affected edges or faces across those samples.','',
        '| Region | Poses | Short edges | Long edges | Reversed faces | Normal offsets over 45 degrees | Collapsed faces |',
        '| --- | --- | --- | --- | --- | --- | --- |']
    for part,g in data['groups'].items():
        test=g['extremes']
        pairs=[str(test['before'][k])+' to '+str(test['after'][k])for k in ('short','long','reverse','shading','collapse')]
        lines+=['| '+part+' | '+str(test['frames'])+' | '+' | '.join(pairs)+' |']
    return lines+['']


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--tag',default='Ready')
    parser.add_argument('--proof',default='Proof')
    parser.add_argument('--scan',default='Clock')
    parser.add_argument('--film',default='ProofFilm')
    parser.add_argument('--partial',action='store_true')
    opt=parser.parse_args()
    out=WORK/('legAstraDense'+opt.proof)/('legAstraDensePartial'if opt.partial else 'legAstraDenseSummary')
    summary={who:report(who,opt)for who in ('mr-color','ms-color')}
    lines=['# Lower legs in motion','',
        'Each actor has an independent additive payload for each corrected region. The files reuse the existing morph targets. They leave the bind mesh, joint transforms, skin weights, nails and textures unchanged. Apply the payloads once to sleeveM103 for Mr and detailF91 for Ms.','',
        'The seven staged34 exercises use direct skin evaluation. The set100 scan uses an equivalent CPU kernel with direct probes at earlier contact poses, periodic intervals and every flagged intersection. Each check covers same-leg edge and triangle pairs when at least one vertex was edited or involved in an earlier crossing. The left side of Mr only needed foot and ankle checks. The other three legs include the thigh below the hip. Opposite-leg and whole-body contacts are outside this test.','',
        'Edge flags use lengths below 35 percent or above twice the resting length for edges from 1.5 mm up to 40 mm. Collapse means a face has less than 10 percent of its resting area. Shading compares the face normal with the mean skinned vertex normal. Non-workout poses retain some extreme compression, stretch and shading outliers.','']
    for who,data in summary.items():lines+=table(who,data)
    out.with_suffix('.json').write_text(json.dumps(summary,indent=2))
    out.with_suffix('.md').write_text('\n'.join(lines),encoding='utf-8')
    print(out)
