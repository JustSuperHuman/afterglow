"""Summarize the immutable handoff and evidence for the two side additions."""
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d

W=Path(__file__).resolve().parents[2]/'artifacts'/'color-refine'
metrics=W/'metrics'
LOWER='waistAstraJoined15'
SIDE='waistAstraTrim4'
COMBINED='waistAstraJoint19'


def read(kind,who,suffix):
    return json.loads((metrics/f'{kind}-{who}-{suffix}.json').read_text())


def entry(tag,who,mask):
    f=W/'work'/tag/who/(tag+'-'+mask+'.npz')
    with np.load(f)as d:
        info={'file':f.relative_to(W).as_posix(),'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),
              'vertices':len(d['ix']),'controls':len(d['names']),
              'staticPeakMM':round(float(np.linalg.norm(d['baseP'],axis=1).max()*1000.),4) if 'baseP'in d else 0.}
    return info


def profiles(who):
    spec=([(1,460,550),(5,449,533)]if who=='mr-color'else[(1,516,609)])
    result=[]
    for col,low,high in spec:
        row={}
        for label,stage in [('joint19',COMBINED),('trimmed',SIDE)]:
            raw=np.loadtxt(metrics/f'{stage}-{who}-profile.csv',delimiter=',')
            y=raw[:,0]
            change=np.diff(gaussian_filter1d(raw[:,col],3.),2)
            local=change[(y[1:-1]>low)&(y[1:-1]<high)]
            row[label]=round(float(abs(local).max()),6)
        row.update(column='image-left'if col==1 else 'image-right',screenY=[low,high],
                   peakReductionPercent=round(100.*(1.-row['trimmed']/row['joint19']),1))
        result.append(row)
    return result


def one(who):
    src=read(LOWER,who,'merged')
    summary=read(LOWER,who,'summary')
    check=read(SIDE,who,'motion')
    bank=read(SIDE,who,'wide')['library']
    hand=read(SIDE,who,'hands')
    shift=read(SIDE,who,'travel')
    risk=read(COMBINED,who,'risk')
    assert sum(c['frames']for c in check.values())==1673
    assert not any(sum(c['strain']) or c['contacts']for c in check.values())
    assert not any(h['hits']for h in hand.values())
    assert not summary['new'] and not bank['hard']
    return dict(
        lower=entry(LOWER,who,'Waist'),lowerSource=src['parent'],lowerArmHashes=src['unchangedControlHashes'],
        side=entry(SIDE,who,'Side'),sideSource='joint19',sideProfile=profiles(who),
        libraryHardBefore=[summary['source']['bank']['strain'][k]for k in
                          ['wide','tight','flip','collapsed','foreshortened']],
        libraryHardAfter=[summary['result']['bank']['strain'][k]for k in
                         ['wide','tight','flip','collapsed','foreshortened']],
        posesWithCrossingsInJoint19={k:v['poses']for k,v in risk.items()if k!='screens'},
        newAffectedLibraryFramesAfterTrim=bank['additional'],
        correctedMotion=check,
        smallestFingerGapMM=min(v['gapMM'][0]for v in hand.values()),
        maxShiftPerFrameMM=max(v[2]for v in shift.values()),
        diagnosticTable=f'metrics/{COMBINED}-{who}-risk.csv',
        preview=f'review/{SIDE}-{who}-profile.jpg')


if __name__=='__main__':
    d=dict(steps=[
        'Apply waistAstraJoined15:waistAstraJoined15-Waist only once to the indicated proportion trial. This includes the entire historical waist or corsage and inseam stack.',
        'joint19 already contains the first step. Use only waistAstraTrim4:waistAstraTrim4-Side on that combined trial.',
        'Both transfers were verified with material_transfer.combine without baking a model.'],
        validation=[
        'The library contains 5,503 poses per character. Hard counts are long edges, short edges, flipped normals, collapsed faces and low projected area, in that order.',
        'The side test evaluates the changed faces, material edges, and intersections with the complete pelvic domain in the selected staged19 takes including release and switch. It also evaluates the interpolated poses.',
        'The silhouette comparison reports absolute peak second differences on a 3-pixel smoothed horizontal coordinate sampled at each screen row. It measures a contour change, not a mesh clearance.',
        'Crossing classes count each pose once using the longest span between a segment and a face in rest space. Signed penetration estimates are approximate and not correction distances.'],
        characters={who:one(who)for who in ['mr-color','ms-color']})
    path=metrics/'waistAstraHandoff.json'
    path.write_text(json.dumps(d,indent=2))
    print(path)
