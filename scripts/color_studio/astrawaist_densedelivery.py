"""Assemble the ordered integration records and separate audit scopes."""
from astrawaist_densemanifest import *
from collections import Counter

METRIC=W/'metrics'
RECIPES={'mr-color':dict(wave=29,earlier=['Line17'],start='sleeveM103',fan='waistAstraDenseLine17'),
         'ms-color':dict(wave=35,earlier=['Line18','Fold28'],start='detailF91',fan='waistAstraDenseFold28')}


def record(who,tag,end):
    return METRIC/(PREFIX+tag+'-'+who+'-'+end)


def load_record(who,tag,end):
    return json.loads(record(who,tag,end).read_text())


def counts(who,tag,part):
    out={}
    for condition in ['old','new']:
        with np.load(record(who,tag,part+'-'+condition+'.npz')) as d:info=summary(d)
        out[condition]=dict(rows=info['frames'],hard=info['hardRows'],over2=info['strain'][0],
                          under035=info['strain'][1],reversals=info['strain'][2],under013=info['strain'][3],
                          collapsed=info['strain'][4],normalCosUnder06=info['strain'][5],
                          allCuts=info.get('allCuts',0),allCutRows=info.get('allRows',0),
                          completeLocal=info.get('completeLocal',[0,0]))
    out['peakShiftMM']=info.get('peakMM')
    return out


def delivery(who,recipe):
    wave=str(recipe['wave'])
    out=dict(actor=who,provisionalOriginal=recipe['start'],registration='high152',order=[],alreadyInHigh152=[])
    for short in recipe['earlier']+['Wave'+wave]:
        tag=PREFIX+short
        folder=W/'work'/tag/who
        for file in sorted(folder.glob('*'+tag+'*.npz')):
            existing=W/'work'/'high152'/who/file.name
            entry=dict(file=file.relative_to(W).as_posix(),sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                       bytes=file.stat().st_size)
            if existing.is_file():
                assert existing.read_bytes()==file.read_bytes()
                out['alreadyInHigh152'].append(entry)
            else:out['order'].append(entry)
    index=load_record(who,'Wave'+wave,'indices.json')
    reference=index['checks']['high152']
    assert all(row['matched']==row['size'] for row in reference['patches'])
    out['unbakedMap']=reference['map']
    out['registrationDetails']=load_record(who,'Host'+wave,'unbaked.json')
    out['support']=load_record(who,'Wave'+wave,'proof.json')['support']
    out['timeline']='set163'
    out['wholeLowerTrunkWindows']=counts(who,'Chart'+wave,'library')
    out['incrementOnlyFullClock']=counts(who,'Full'+wave,'library')
    out['incrementOnlyStressBank']=counts(who,'Quick'+wave,'bank')
    out['allWaistLayersStaged34']=counts(who,'Combined'+wave,'film')
    out['staged34Palms']=load_record(who,'Combined'+wave,'hands.json')
    out['evidence']=[record(who,key,end).relative_to(W).as_posix() for key,end in [
        ('Wave'+wave,'indices.json'),('Wave'+wave,'proof.json'),('Wave'+wave,'handoff.json'),
        ('Full'+wave,'clearance.json'),('Chart'+wave,'windows.json'),
        ('Wave'+wave+'Lit','clay.png'),('Wave'+wave+'Diag','clay.png')]]
    assert all((W/v).is_file() for v in out['evidence'])
    return out


if __name__=='__main__':
    record0={who:delivery(who,recipe) for who,recipe in RECIPES.items()}
    file=METRIC/(PREFIX+'Delivery163.json')
    file.write_text(json.dumps(record0,indent=2))
    print(file)
    for who,detail in record0.items():
        print(who,[v['file'] for v in detail['order']],detail['incrementOnlyFullClock'],flush=True)
