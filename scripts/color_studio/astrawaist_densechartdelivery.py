"""Self-contained incremental evidence for the set178 central shorts treatment."""
from astrawaist_densedelivery import *


def selected_windows(key,who):
    record0=load_record(who,key,'windows.json')
    result={}
    for kind in ('old','new'):
        if kind not in record0:continue
        groups={}
        for item in record0[kind]:
            slug=item['motion'].rsplit(' / ',1)[0]
            row=groups.setdefault(slug,dict(frames=0,cuts=0,localCuts=0,short=0,reversed=0,
                                     collapsed=0,hitRows=[]))
            row['frames']+=1
            row['cuts']+=item['hits']
            if item['hits']:row['hitRows'].append(item['row'])
            row['short']+=item['strain'][1]
            row['reversed']+=item['strain'][2]
            row['collapsed']+=item['strain'][4]
            for e in item['components']:
                if e['span'] is not None and e['span']<=75. and e['cross']<10.:row['localCuts']+=e['count']
        result[kind]=groups
    return result


def deliver(suffix):
    who='ms-color'
    ref='figure177'
    a='178'+suffix
    tag='Crease'+a
    base=W/'work'/ref/who
    file=W/'work'/(PREFIX+tag)/who/(PREFIX+tag+'-Crease.npz')
    proof=load_record(who,tag,'proof.json')
    index=load_record(who,tag,'indices.json')['checks']
    assert proof['originalShapes']==proof['finalShapes']
    assert proof['descriptorPairs']==0 and proof['neutralPeak']<1.e-7
    assert proof['support']['separateFromLateralGate']
    with np.load(file)as d:
        assert not np.any(d['n'])
        assert all('HipAir' not in name for name in d['names'])
        assert len(set(d.files)-{'ix','rawIndex','p','n','names'})==0
        rawMap=d['rawIndex']
    assert index[ref]['patches'][0]['matched']==len(rawMap)
    metadata=dict(who=who,reference=ref,timeline='set178',registration='unbaked',
             file=file.relative_to(W).as_posix(),sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
             bytes=file.stat().st_size,vertices=len(rawMap),baseActor=(base/'base.txt').read_text().strip(),
             rawMap=index[ref]['map'],sameOrderHigh152=bool(index['high152']['identicalToSource']),
             sameOrderRaised152=bool(index['raised152']['identicalToSource']),
             shapes=proof['finalShapes'],newShapes=0,support=proof['support'])
    eyes=dict(pairedAllRows=counts(who,'Full'+a,'library'),staged34=counts(who,'Test'+a,'film'),
           staged34HandContacts=load_record(who,'Hands'+a,'hands.json'),
           pairedCompleteWindows=selected_windows('Chart'+a,who),
           compactStress=counts(who,'Test'+a,'bank'))
    wide=load_record(who,'Wide'+a,'wide.json')
    report={}
    for group in ('old','new'):
        keys=[r for r in wide[group] if r['local']>0]
        report[group]=dict(totalRows=len(wide[group]),localRows=[k['row'] for k in keys],
                           localCuts=sum(k['local'] for k in keys))
    eyes['enlargedStressScope']=report
    evidence=[record(who,key,end).relative_to(W).as_posix()for key,end in [
        (tag,'indices.json'),(tag,'proof.json'),(tag,'handoff.json'),('Full'+a,'clearance.json'),
        ('Chart'+a,'windows.json'),('Wide'+a,'wide.json'),(tag+'Lit','clay.png'),
        ('Hands'+a,'hands.json')]]
    assert all((W/f).is_file() for f in evidence)
    out=dict(metadata=metadata,measurements=eyes,evidence=evidence,
             tableMr=selected_windows('Chart178','mr-color')['new'])
    target=METRIC/(PREFIX+'Delivery'+a+'.json')
    target.write_text(json.dumps(out,indent=2))
    print('file',target,flush=True)
    print(metadata,flush=True)
    print('calculated',eyes['pairedAllRows'],eyes['staged34'],eyes['enlargedStressScope'],flush=True)
    print('hand contacts',eyes['staged34HandContacts'],flush=True)


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('suffix')
    deliver(arg.parse_args().suffix)
