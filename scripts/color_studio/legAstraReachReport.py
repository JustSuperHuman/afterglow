"""Assemble the private raised148 motion pilot notes from verified records."""
import json
from pathlib import Path
import numpy as np

W=Path(__file__).resolve().parents[2]/'artifacts'/'color-refine'
OUT=W/'legAstraReachDelivery'
SOURCE=W/'legAstraReachVerify18'
CONTROL=[2850,2912,18900,24823,24894,25416,62113,65476]


def total(x):
    return int(sum(x.values()))


def actor(who):
    result={}
    survey=SOURCE/who
    active=set()
    source=set()
    cleared=set()
    offered=set()
    windows=[]
    segments={}
    before=air=hip=others=0
    for side in ['Left','Right']:
        name=f'legAstraReach{side}'
        check=json.loads((survey/(name+'Check.json')).read_text())
        z=np.load(survey/(name+'Check.npz'))
        src=np.load(W/'legAstraReachMeasure'/who/(name+'.npz'))
        counts=src['counts']
        r=src['rows']
        keep=z['rows']
        air+=int(counts[r].sum())
        before+=int(counts.sum())
        source.update(map(int,np.flatnonzero(counts)))
        cleared.update(map(int,r))
        assert not active.intersection(keep)
        active.update(map(int,keep))
        offered.update(map(int,keep[z['angle']>1.]))
        assert not (set(CONTROL)&active)
        assert check['afterAir']==0 and check['directDiscrepancy']==0
        assert not check['afterOthers'] and not check['hipAfter'] and not check['moreRows']
        assert not z['after'].any()
        assert np.array_equal(z['before'][:,0],counts[keep])
        assert check['motion']['hipError']==check['motion']['bendError']==check['motion']['supportFootError']==0
        hip+=total(check['hipBefore'])
        others+=sum(total(q)for q in check['beforeOthers'].values())
        for window in check['windows']:
            window.update(side=side)
            assert window['after']==0 or window['before']==window['after']
            windows.append(window)
        j=int(np.flatnonzero(np.isclose(src['lateral'],.38))[0])
        segments[side]=dict(
            active=int(len(keep)),motion=check['motion'],soleMm=check['soleMinimum'],
            maxBracketedAngle=round(float(src['minimum'][:,j,0].max()),3),
            supportRows=np.setdiff1d(np.flatnonzero(counts),r).tolist(),
            screenedRows=r.tolist(),otherBefore=check['beforeOthers'],hipBefore=check['hipBefore'])
    assert not (active&(source-cleared))
    assert not (cleared-active)
    result.update(coverage=len(counts),activeFrames=len(active),aboveOneDegree=len(offered),
        before=before,beforeFrames=len(source),airborne=air,airFrames=len(cleared),
        after=before-air,keptFrames=len(source-cleared),localHip=hip,otherRegions=others,
        segments=segments,windows=sorted(windows,key=lambda w:w['lo']))
    probes=json.loads((OUT/who/'legAstraReachExamples.json').read_text())
    result['probeDegrees']={str(k):max(p['degrees']for p in probes if p['row']==k)for k in sorted(set(p['row']for p in probes))}
    result['survey']=json.loads((W/'legAstraReachSurvey'/who/'legAstraReachContact.json').read_text())
    return result


def main():
    summary={who:actor(who)for who in ['mr-color','ms-color']}
    (OUT/'legAstraReachReview.json').write_text(json.dumps(summary,indent=2))
    lines=['# High knee and torso contact review','',
        'Private pilot on raised148, set145 and the all149 collision records. The source clock covers 66,106 samples for each actor. Each count represents an edge crossing a triangle with more than 135 mm separation in the bind surface, in either direction. A seam can produce many such records. The count is not penetration depth.','',
        '| Actor | Original crossings | Free leg crossings | Free leg frames | Remaining crossings | Remaining frames | Changed poses | Over 1 degree |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for who,row in summary.items():
        print(who,{k:v for k,v in row.items()if isinstance(v,int)})
        print('probes',row['probeDegrees'])
        counts=[row[k]for k in ['before','airborne','airFrames','after','keptFrames','activeFrames','aboveOneDegree']]
        lines+=['| '+who+' | '+' | '.join(f'{i:,}' for i in counts)+' |']
    lines+=['','## Observations','',
        'At 18,900 both ankles are low and the thigh overlaps the upper chest during a compact tuck. Moving the thigh would disturb support. At 62,549 the right foot is high and the overlapping thigh runs up the abdomen toward the chest. Turning the free thigh slightly down and away retains the folded knee. At 24,889 the low leg is on the supporting side of an inverted movement, so it is excluded. The smaller ballet seam at 29,489 consists of same-hip records. The one at 29,561 also crosses the trunk.','',
        'The following extents measure the longest principal dimension of the crossing curve in the posed body. The height range uses the involved trunk vertices in bind space relative to the hips.','',
        '| Actor | Row | Curve extent, mm | Trunk height, mm | Crossings |',
        '|---|---:|---:|---:|---:|']
    for who,row in summary.items():
        for x in row['survey']:
            y=x['trunkAboveHipMm']
            if len(y):
                lines+=[f"| {who} | {x['row']} | {max(x['bounds']):.1f} | {y[0]:.1f} to {y[1]:.1f} | {x['count']} |"]
    lines+=['','## Effect on motion','',
        'Re-skinning reproduces every selected source crossing count. All changed frames clear the tested leg and trunk pairs. The same-hip and other-region checks on those legs show no remaining crossings above the same threshold. The hip pivot, opposite foot and knee bend stay fixed to numerical precision. Peak displacements below refer to freely moving joints.','',
        '| Actor | Leg | Peak turn | Knee, mm | Ankle, mm | Toe base, mm | Lowest sole, mm | Peak knee acceleration before and after, mm per sample squared |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for who,row in summary.items():
        for name,entry in row['segments'].items():
            q=entry['motion']
            k=q['knee']
            lines+=[f"| {who} | {name} | {q['peakAngle']:.2f}° | {k['peakMm']:.1f} | {q['foot']['peakMm']:.1f} | {q['toes']['peakMm']:.1f} | {entry['soleMm'][1]:.1f} | {k['before']['accelPeak']:.1f} to {k['after']['accelPeak']:.1f} |"]
    lines+=['','A cap of 10 or 12 degrees would leave the deepest collisions. Bisection at fixed sweep direction puts the largest clearance requirement near 21 degrees for Mr and 24 for Ms. The supporting foot and the eight posture test rows stay unchanged. This is a pose-level tradeoff. Check the combined motion again after separate posture work.','',
        '## Window results','',
        '| Actor | Side | Sample interval | Clip and strongest sample | Crossings before | After | Peak turn |',
        '|---|---|---:|---|---:|---:|---:|']
    for who,row in summary.items():
        for x in row['windows']:
            lines+=[f"| {who} | {x['side']} | {x['lo']} to {x['hi']} | {x['motion']} | {x['before']} | {x['after']} | {x['turn']:.2f}° |"]
    lines+=['','## Integration','',
        'Use legAstraReachRule.py and legAstraReachTables.json. Apply after step.cross and before the normal helper rotations and driven shape evaluation. The tables use a common scale row followed by four centers with their gains. Ms has one more scale, center and gain for the lateral fold. Evaluate both sides from the original input pose, with world axes and meters. Read legAstraReachExamples.json under each actor for numerical checks.','',
        'The signed lateral direction points outward for the selected leg. Form the forward vector from left hip minus right hip crossed with the normalized hips-to-upper-spine direction U. The thigh direction d runs from the hip pivot to the knee. Rotate the whole upper-leg branch once at the hip around the normalized cross product of d with 0.38 times the lateral direction minus U. The foot height and angle gates, radial profiles and smoothing are in the reference function sample. No frame numbers, clip names, manual weights or state enter the rule.','',
        'The source and trial figures are in legAstraReachVerify18 under each actor. Survey views are in legAstraReachSurvey. Orange highlights mark seam neighborhoods. Profile views omit the arms to expose the underlying contact. The full-body views include them.','']
    (OUT/'legAstraReachReview.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':main()
