"""Merge the independent audit reports of a single optional finish layer."""
from astrawaist_densedelivery import *
from astrawaist_densechartdelivery import selected_windows


def exposure(data):
    out={}
    for name,flag in [('reversed',lambda r:r['projection']<0.),('small',lambda r:r['area']<.1)]:
        rows=[r for r in data['records'] if flag(r)]
        count=len(rows)
        out[name]=dict(events=count,poses=len({r['row'] for r in rows}),
                    visibleEvents=sum(1 for r in rows if r['visibleViews']),
                    maxScreenAreaMM2=max((r['maxProjectedMM2'] for r in rows),default=0.),
                    summedAngleMeansMM2=round(sum(r['meanProjectedMM2'] for r in rows),5),
                    meanVisibleAnglePercent=round(100.*sum(r['visibleViews'] for r in rows)/
                                   (max(count,1)*data['directions']),4))
    return out


def deliver(n):
    who='ms-color'
    tag='Face'+str(n)
    full='Full'+tag
    probe='Try'+tag
    base='Stack179'
    source=load_record(who,base,'base.json')
    proof=load_record(who,tag,'proof.json')
    index=load_record(who,tag,'indices.json')['checks']
    manifest=load_record(who,tag,'handoff.json')
    raw=index[PREFIX+base]
    assert raw['patches'][0]['matched']==proof['changedVertices']
    assert proof['base']==PREFIX+base and proof['descriptorPairs']==0 and proof['neutralPeak']<1.e-7
    folder=W/'work'/(PREFIX+tag)/who
    file=folder/(PREFIX+tag+'-Crease.npz')
    stack=W/'work'/(PREFIX+base)/who
    earlier=W/'work'/'figure177'/who
    for f in earlier.glob('*.npz'):
        if f.name!='grips.npz':assert f.read_bytes()==(stack/f.name).read_bytes()
    packet=manifest['patches'][0]
    assert packet['sha256']==hashlib.sha256(file.read_bytes()).hexdigest()
    packet.update(file=file.relative_to(W).as_posix(),actor=who,order='additive after M',
            vertexOrdering='unbaked',source=source,sourceMap=raw['map'],mesh=raw['mesh'],
            unchangedBind=proof['neutralPeak']==0.,controlCount=proof['finalShapes'],
            unaffectedControls=proof['independentControls'],newControls=2*proof['descriptorPairs'],
            frameWindow=proof['support'])
    with np.load(file) as d:
        packet.update(normalSites=int(np.any(d['n']!=0.,axis=(0,2)).sum()),
                      positionSites=int(np.any(d['p']!=0.,axis=(0,2)).sum()))
        assert all('Knee' not in s and 'HipAir' not in s for s in d['names'])
        basePatch=stack/(source['main']+'-Crease.npz')
        with np.load(basePatch)as x:assert np.isin(d['rawIndex'],x['rawIndex']).all()
    views=[load_record(who,k,'exposure.json') for k in (base,tag)]
    assert views[0]['directions']==views[1]['directions']
    vis=dict(directions=views[0]['directions'],pointsPerTriangle=views[0]['pointsPerTriangle'],
             kind='Orthographic rays against all posed actor triangles',
             before=exposure(views[0]),after=exposure(views[1]))
    paired=counts(who,full,'library')
    movie=counts(who,probe,'film')
    paired['peakNormalDegrees']=manifest['audit'][full]['library-new']['normalPeakDegrees']
    movie['peakNormalDegrees']=manifest['audit'][probe]['film-new']['normalPeakDegrees']
    wider=load_record(who,'Wide'+tag,'wide.json')
    wide={part:{str(row['row']):row['local'] for row in wider[part] if row['local']} for part in ('old','new')}
    clearance=load_record(who,full,'clearance.json')
    touches=load_record(who,'Hands'+tag,'hands.json')
    stages=selected_windows('Chart'+tag,who)
    evidence=[record(who,key,end).relative_to(W).as_posix()for key,end in [
        (tag,'indices.json'),(tag,'proof.json'),(tag,'handoff.json'),(full,'clearance.json'),
        ('Chart'+tag,'windows.json'),('Wide'+tag,'wide.json'),(tag+'Lit','clay.png'),
        (tag+'WideLit','clay.png'),(tag+'Trace','clay.png'),(base,'exposure.json'),
        (tag,'exposure.json'),('Hands'+tag,'hands.json')]]
    assert all((W/f).is_file() for f in evidence)
    summary=dict(layer=packet,timeline='set178',allRows=paired,staged34=movie,exerciseHandContacts=touches,
            completeWindows=stages,syntheticReaches=wide,visibleFoldEvents=vis,
            comparison=clearance['library'],evidence=evidence)
    target=METRIC/(PREFIX+'Delivery'+tag+'.json')
    target.write_text(json.dumps(summary,indent=2))
    print('file',target,flush=True)
    print('packet',packet['file'],packet['sha256'],packet['vertices'],'normal edits',packet['normalSites'],flush=True)
    print('position',paired,'staged',movie,'hands',touches,flush=True)
    print('visibility',vis,flush=True)
    print('stress',wide,flush=True)


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('index')
    deliver(arg.parse_args().index)
