"""Summarize ray tests and the separately validated normal correction."""
from pathlib import Path
import json
import argparse
import numpy as np


W=Path(__file__).resolve().parents[2]/'artifacts'/'color-refine'
base=W/'legAstraDenseVisible'


def read(path):
    return json.loads(path.read_text())


def detail(path):
    d=np.load(path)
    center=d['bind'][d['iv']].mean(1)
    values=[]
    for name,sel in [('short',d['kind']==0),('reverse',d['reverse']),('collapse',d['collapse'])]:
        use=d['amount'][sel]
        projected=d['visibility'][sel].max(1)
        count=int(len(use))
        area=float(projected.max())if count else 0.
        values.append(dict(name=name,count=count,small=int((use<1.).sum()),
            hidden=int((projected==0.).sum()),visibleOverOne=int((projected>1.).sum()),
            projectedPeak=round(area,4),
            prominentRows=np.unique(d['rows'][sel][projected>1.]).tolist(),
            regions=[dict(row=int(row),count=int((sel&(d['rows']==row)).sum()),
                bindCenterMm=center[sel&(d['rows']==row)].mean(0).round(2).tolist())for row in np.unique(d['rows'][sel])]))
    return dict(poses=len(d['poses']),rays=len(d['dirs']),results=values)


def run(tag):
    proof=W/('legAstraDense'+tag+'Proof')
    target=W/('legAstraDense'+tag)/'mr-color'/'legAstraDenseForefootNormals.npz'
    proof.mkdir(exist_ok=True)
    summary=read(proof/'mr-color'/'legAstraDenseNormalGuard.json')[0]
    assert summary['label']==tag+'/ForefootNormals'
    report={}
    source=np.load(target)
    assert not np.any(source['p'])
    old=np.load(W/'legAstraDenseFinal'/'mr-color'/'legAstraDenseLeftFoot.npz')
    assert np.isin(source['ix'],old['ix']).all()
    lines=['# Toe and foot assessment','',
        'The close-ups use the authored surface and a second rendering of the same geometry using its area-weighted mesh normals. Orange marks reversed or compressed faces. Blue marks shortened edges.','',
        'Four points on each flagged element were tested against the same foot, nails and lower leg from 98 directions. Projected exposure is an estimate from those views. Other limbs or clothing can obscure additional areas.','',
        '| Foot | Stress poses | Short edges | Under 1 mm | Reversed faces | Largest visible reversal in mm² | Collapsed faces |',
        '| --- | --- | --- | --- | --- | --- | --- |']
    for who,tag in [('mr-color','Mr'),('ms-color','Ms')]:
        for side in ['Left','Right']:
            record=detail(base/who/f'legAstraDense{side}Visibility.npz')
            report[tag+side]=record
            s,v,c=record['results']
            lines.append(f"| {tag} {side.lower()} | {record['poses']} | {s['count']} | {s['small']} | {v['count']} | {v['projectedPeak']:.3f} | {c['count']} |")
    lines+=['','Counts are element-frame pairs on the portions of the Final surface tested in the original stress sample. A short edge has less than 35 percent of its resting length. A collapsed triangle retains less than one tenth of its resting area. A reversal means the triangle and the mean of its three posed shading normals disagree by more than 90 degrees.','',
        'The largest exposed discrepancy occurs at the root of Mr’s left big toe in Thriller groove, rows 15101 and 15102. The authored shading creates a visible hollow. The same mesh under geometric normals has a rounded contour. Three reversed face samples in these two poses project above 1 mm².','',
        'The narrow web folds on the right toes and the shaded line at extreme ankle flexion remain in the geometry. In particular, the deep ankle crease in Funk locking, rows 61046 to 61049, is visible from the front and side in extreme rotation. Both normal treatments show it. The preceding same-leg contact checks found no crossing. Retaining this geometry also retains the tested sole heights.','',
        '## Optional normal correction for Mr','',
        f"Apply `{target.relative_to(W).as_posix()}` once after Final. It adjusts normals on {len(source['ix'])} existing left forefoot vertices via the eight existing toe and ankle drivers. All position coefficients in the additive file are exactly zero. The contact, length and area results therefore stay fixed. No changes are proposed for the other three feet.",'',
        'The checks below use every affected triangle with resting area over 1.25 mm². The 361 stress poses and the ordinary stances are subsets of the complete motion scan.','',
        '| Sample | Poses | Reversals before and after | Over 45° before and after | New over 45° | Mean vertex rotation | Maximum vertex rotation |',
        '| --- | --- | --- | --- | --- | --- | --- |']
    for name,label in [('stage','Staged exercises'),('stress','Stress poses'),('ordinary','Ordinary stances'),('set100','Complete motion scan')]:
        m=summary[name]
        lines.append(f"| {label} | {m['count']} | {m['rev'][0]} to {m['rev'][1]} | {m['shade'][0]} to {m['shade'][1]} | {m['newShade']} | {m['meanDeg']:.3f}° | {m['peakDeg']:.3f}° |")
    residual=detail(proof/'mr-color'/'legAstraDenseLeftVisibility.npz')
    hero=read(proof/'mr-color'/'legAstraDenseCompare.json')
    time=read(proof/'mr-color'/'legAstraDenseTemporal.json')
    drift=time['groove']['maxAngle']
    extension=time['extension']['maxAngle']
    gains=[1.-r['errors']['Normal correction']['rmse']/r['errors']['Final']['rmse']for r in hero if r['frame']in (15101,15102,15107)]
    j=residual['results'][1]
    assert summary['set100']['rev'][1]==j['count']
    lines+=['','Ordinary stances use a moderate range of ankle and toe responses. The limits are in `astraleg_densenormguard.py`. Rotations compare the two posed shading directions. The mean includes unchanged neighbors needed to evaluate each triangle.','',
        f"The largest rotations occur where the authored normals point away from the foot. In the 55 mm close-ups for Thriller groove frames 514, 515 and 520, the root mean square pixel difference from the mesh-normal reference falls by {min(gains)*100.:.1f} to {max(gains)*100.:.1f} percent. A softer shadow remains at the toe root.",'',
        f"The {j['count']} remaining reversals across all 66,106 poses occur in the narrow toe fold at rows 17370 through 17378. The largest visible projected area in 98 sampled directions is {j['projectedPeak']:.4f} mm². The stress sample does not contain those nine rows.",'',
        f"The time check covers {time['all']['intervals']} adjacent frame pairs near the largest changes in shading. The maximum direction change between consecutive frames at the toe root in Thriller groove falls from {drift[0]:.1f}° to {drift[1]:.1f}°. The corresponding geometric maximum is {drift[2]:.1f}°. At extreme extension in Thriller finale the maximum rises from {extension[0]:.1f}° to {extension[1]:.1f}°. The maximum across the same geometric region is {extension[2]:.1f}°.",'',
        f"The largest turn occurs at vertex {time['extension']['vertex']} between rows 17451 and 17452. At this particular vertex the geometric normal rotates {time['extension']['worstDirections'][2]:.1f}°. This point lies in a shaded crease. At row 17452 its six adjoining triangles project to at most 1.57 mm² in the sampled directions. The matched images show no obvious flash. The extension sheet shows rows 17450 through 17453 from top to bottom. Its columns show context, Final, corrected normals, mesh normals and highlighted triangles.",'',
        '[Matched views](mr-color/legAstraDenseMatched.png) · [Reference shading](mr-color/legAstraDenseCompare.png) · [Residual fold](mr-color/legAstraDenseLeftClose.png) · [Extreme extension](mr-color/legAstraDenseExtension.png)','']
    (proof/'legAstraDenseAssessment.md').write_text('\n'.join(lines),encoding='utf-8')
    (proof/'legAstraDenseAssessment.json').write_text(json.dumps(dict(visibility=report,normalGuard=summary,residual=residual,closeUpGains=gains,temporal=time),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='OptionalStable')
    run(p.parse_args().tag)
