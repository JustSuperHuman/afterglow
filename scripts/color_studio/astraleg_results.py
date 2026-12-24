"""Collect the leg review in a small machine-readable digest.

Run after astraleg_audit, astraleg_quality, astraleg_proof and material_transfer.
An incomplete study remains marked incomplete. Values in the report use mm.
"""
from pathlib import Path
import argparse
import json
from hashlib import sha256
import numpy as np

W=Path(__file__).resolve().parents[2]/'artifacts'/'color-refine'
BASE=W/'legAstraReview'
SOURCES={'mr-color':'scapula21','ms-color':'inseamMs4'}
LEGS=('Left','Right')

def digest(tag,merge,study=None):
    out=BASE/tag
    sources={'mr-color':'proportionM15','ms-color':'proportionF15'}if study else SOURCES
    missing=[]
    def read(name):
        path=out/(name+'.json')
        if study and not path.exists()and name.endswith(('-sculpt','-quality-stress','-quality-heel')):
            path=BASE/study/path.name
        if not path.exists():
            missing.append(path.name)
            return {}
        return json.loads(path.read_text())
    failures=[]
    def check(ok,msg):
        if not ok:failures.append(msg)
    report={'tag':tag,'region':'Lower limbs','units':'millimetres',
            'sources':sources,'transfer':{},'actors':{},
            'method':[
                'The protected region includes the contact sole and nail beds.',
                'Per-side patches add rest and corrective deltas on existing rig keys.',
                'Regional intersection tests use the original material masks, excluding nail plates.',
                'Floor testing includes nail plates and compares the same original support vertices.',
                'Loaded zones have at least one vertex within 2 mm of the floor. Motion of entirely airborne heel or toe zones is reported separately.',
                'Corner residual is the maximum local projection beyond a 9 mm Gaussian profile of the bent knee at squat frame 55.',
                'Edge strain loss is the sum of squared excursions below 0.69 or above 1.30 of each rest edge length.',
                'Shape metric pairs are before, after. Edges are 1.5 through 40 mm long. Triangle double area must exceed 2.5 square mm.',
                'The badNormals and reversed counts mark geometric face normals more than 45 and 90 degrees from the mean skinned vertex normal.',
                'The four oblique samples are unusually severe toe bends from the free-motion bank, separate from the exercise clips.'
            ]}
    if study:
        report['sourceStudy']=study
        report['method']+=[
            'The original study provides static displacement magnitudes and the four toe and two heel stress diagnostics.',
            'The conversion preserves the target arm rigs and their own skin weights. The weight comparison measures all lower-leg sites that differ across these rigs.',
            'Conversion files retain the native studio units. Posed position differences below are in mm.'
        ]
    for who,src in sources.items():
        actor=report['actors'][who]={}
        if study:
            conversion=read(who+'-conversion')
            impacts=read(who+'-weights')
            if conversion and impacts:
                applied=conversion['after']
                check(not any(applied[k]['different']for k in ('P','N','J','D')),who+' static fields')
                check(not applied['POSITION'] and not applied['NORMAL'],who+' driver fields')
                actor['conversion']={
                    'source':conversion['source'],'target':conversion['target'],
                    'rawVertices':conversion['rawCount'],
                    'differentWeightRows':applied['W']['different'],
                    'largestWeightDifference':applied['W']['max'],
                    'differentPositionFields':len(applied['POSITION']),
                    'differentNormalFields':len(applied['NORMAL']),
                    'weightImpact':impacts['clips']
                }
        if (out/(who+'-pressure.json')).is_file():
            actor['toePressure']=read(who+'-pressure')
        if (out/(who+'-clearance.json')).is_file():
            actor['clearance']=read(who+'-clearance')
        report['transfer'][who]=f"material_transfer.py {who} {src} {merge} '{tag}:legAstra-*'"
        sculpt=read(who+'-sculpt')
        for side in LEGS:
            name=f'{who}-{side}'
            changes=sculpt.get(side,{}).copy()
            for k in ('minHeight','maxHeight'):
                if k in changes:changes[k]*=1000.
            data=actor[side]={'changes':changes}
            file=f'legAstra-{side}.npz'
            patch=W/'work'/tag/who/file
            copy=W/'work'/merge/who/file
            if not patch.exists():missing.append(str(patch))
            elif not copy.exists():missing.append(str(copy))
            else:
                with np.load(patch) as a,np.load(copy) as b:
                    same=(set(a.files)==set(b.files) and all(np.array_equal(a[k],b[k])
                          for k in a.files if k!='ix'))
                    finite=all(np.isfinite(a[k]).all() for k in ('baseP','p','baseN','n'))
                    moved=np.zeros(len(a['ix']),bool)
                    for k in ('baseP','p','baseN','n'):
                        x=a[k].reshape(-1,len(moved),3)
                        moved|=np.any(x!=0.,axis=(0,2))
                    check(same and finite and moved.all(),name+' patch data')
                    data['transfer']={'sameRawPayload':same,'allEdited':bool(moved.all()),
                        'finite':bool(finite),'controls':len(a['names']),
                        'file':str(patch.relative_to(W)),
                        'sha256':sha256(patch.read_bytes()).hexdigest()}
            groups={'sweep38':['Knee'],'pathTrialJ':['Foot','Shaft'],
                    'stage120':['Knee','Foot','Shaft']}
            if who=='mr-color':groups['formMr7']=groups['stage120']
            samples={'sweep38':38830,'pathTrialJ':5503,'stage120':720,'formMr7':720}
            counts=data['regionalTests']={}
            for take,regions in groups.items():
                counts[take]={}
                for region in regions:
                    key=f'{who}-{take}-{side}{region}'
                    result=read(key)
                    if result:
                        check(result['samples']==samples[take],key+' sample count')
                        check(result['intersections']==0,key+' intersections')
                        counts[take][region]={k:result[k]for k in (
                            'samples','vertices','faces','frames','intersections')}
                        if 'testedTag' in result:
                            counts[take][region]['testedTag']=result['testedTag']
                            counts[take][region]['proof']=result['proof']
                        if 'changedVertices'in result:
                            for key0 in ('changedVertices','changedEdges','changedFaces'):
                                counts[take][region][key0]=result[key0]
            floors=read(name+'-floor')
            data['floor']={}
            for take,values in floors.items():
                rows=list(values.values())
                poses=sum(row['poses']for row in rows)
                check(len(rows)==6 and poses==720,name+' '+take+' floor sample count')
                all_zones=[r[z]for r in rows for z in ('all','heel','ball','tips')]
                zones=[z for z in all_zones if z['pressurePoints']>0]
                raised=[z for z in all_zones if z['pressurePoints']==0]
                row=data['floor'][take]={'poses':poses,
                    'minHeightBefore':min(z['beforeMin']for z in zones),
                    'minHeightAfter':min(z['afterMin']for z in zones),
                    'loadedRegions':len(zones),'airborneRegions':len(raised),
                    'airborneMaxHeightChange':max([0.]+[z['maxDepthChange']for z in raised]),
                    'airborneMaxCentroidChange':max([0.]+[z['maxSupportChange']for z in raised]),
                    **{k:max(z[k]for z in zones)for k in (
                        'maxDepthChange','maxSupportChange','pressurePointShift')}}
                check(max(row['maxDepthChange'],row['pressurePointShift'])<.0001,
                      name+' '+take+' support motion')
                check(row['maxSupportChange']<.01,name+' '+take+' load centroid')
            for suffix,label in [('active-quality','exerciseShape'),
                                 ('pathTrialJ-quality-stress','extremeToes'),
                                 ('pathTrialJ-quality-heel','extremeHeel')]:
                if label=='extremeToes' and side=='Right':continue
                if label=='extremeHeel' and name!='mr-color-Right':continue
                f=read(name+'-'+suffix)
                if not f:continue
                result=data[label]={'samples':f['sampleCount'],'stride':f['stride']}
                if study and label!='exerciseShape' and not (out/(name+'-'+suffix+'.json')).exists():
                    result['testedTag']=study
                if f['corner']:
                    result['cornerResidual']={k:f['corner'][k]['residual'] for k in ('before','after')}
                parts=('foot',) if label!='exerciseShape' else ('foot','shaft','knee')
                for part in parts:
                    result[part]={k:[f['areas'][part][state][k]for state in ('before','after')]
                         for k in ('strain','worst','reversed','badNormals','over2','under035','collapsed')}
                    result[part]['maxPositionChange']=f['peakShift'][part]
            data['views']=[path.name for path in sorted(out.glob(name+'-*.png'))]
    report['missing']=missing
    report['flags']=failures
    report['complete']=not missing and not failures
    if report['complete']:
        legs=[report['actors'][who][side]for who in sources for side in LEGS]
        floors=[f for leg in legs for f in leg['floor'].values()]
        results=[r for leg in legs for t in leg['regionalTests'].values()for r in t.values()]
        report['totals']={
            'intersections':sum(k['intersections']for k in results),
            'kneeSweeps':sum(leg['regionalTests']['sweep38']['Knee']['samples']for leg in legs),
            'freePosesPerRegion':sum(leg['regionalTests']['pathTrialJ']['Foot']['samples']for leg in legs),
            'exerciseFramesPerRegion':sum(k['poses']for k in floors),
            'maxLoadedDepthChange':max(k['maxDepthChange']for k in floors),
            'maxLoadCentroidChange':max(k['maxSupportChange']for k in floors),
            'maxPressureSiteDisplacement':max(k['pressurePointShift']for k in floors)
        }
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--merge',default='legAstraMergeTest')
    p.add_argument('--from-study')
    opt=p.parse_args()
    assert all(k.isalnum() and k.startswith('legAstra')for k in (opt.tag,opt.merge))
    data=digest(opt.tag,opt.merge,opt.from_study)
    path=BASE/opt.tag/'legAstraSummary.json'
    path.write_text(json.dumps(data,indent=2))
    print(path.name,len(data['missing']),'pending',data['flags'],'complete',data['complete'])
