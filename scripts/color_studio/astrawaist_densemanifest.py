"""Record exactly the additive trial files, counts and independent audit scope."""
import argparse
import hashlib
import json
import os
from pathlib import Path
os.environ.update(COLOR_DEVICE='cpu',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',
                  MKL_NUM_THREADS='2',NUMBA_NUM_THREADS='2')
import numpy as np

W=Path(__file__).resolve().parents[2]/'artifacts'/'color-refine'
SRC={'mr-color':'sleeveM103','ms-color':'detailF91'}
PREFIX='waistAstraDense'


def summary(d):
    stats=d['stats']
    obs={'frames':int(len(stats)),'strain':np.rint(stats[:,:12].sum(0)).astype(int).tolist(),
         'hardRows':int((stats[:,:5].sum(1)>0).sum()),'severity':np.round(stats[:,12:14].sum(0),3).tolist()}
    if 'motion' in d and len(d['motion']):
        val=d['motion']
        obs['peakMM']=round(float(val[:,0].max()),5)
        obs['normalPeakDegrees']=round(float(np.degrees(np.arccos(np.clip(val[:,1].min(),-1.,1.)))),4)
    if 'rows' in d:
        rows=d['rows'];bound=d['bound'];spread=d['spread']
        zone=d['zone']
        obs['allCuts']=int(len(rows))
        obs['allRows']=int(len(np.unique(rows)))
        obs['local']={}
        for key in ['all','seam','sideL','sideR','beltR','beltL','rearL','rearR']:
            use=spread<10.
            if key!='all':use&=(zone==key)
            values={}
            for limit in (20.,35.,55.,75.,97.,115.):
                active=rows[use&(bound<=limit)]
                values[str(int(limit))]=[int(len(active)),int(len(np.unique(active)))]
            if key=='all' or values['115'][0]:obs['local'][key]=values
        live=(bound<=75.)&(spread<10.)
        if 'clipped' in d:
            core=live&~d['clipped']&d['edited']
            obs['completeLocal']=[int(core.sum()),int(len(np.unique(rows[core])))]
        ids,count=np.unique(rows[live],return_counts=True)
        obs['localTopRows']=ids[np.argsort(-count)[:24]].tolist()
    return obs


def manifest(who,tag,audits,reference=None):
    base=reference or SRC[who]
    folder=W/'work'/tag/who
    src=W/'work'/base/who
    assert tag.startswith(PREFIX)
    files=sorted(folder.glob('*'+tag+'*.npz'))
    assert len(files) in (1,2)
    result={'who':who,'trial':tag,'base':base,'patches':[],'audit':{}}
    for file in files:
        with np.load(file)as d:
            detail={'file':file.name,'sha256':hashlib.sha256(file.read_bytes()).hexdigest(),
                    'bytes':file.stat().st_size,'vertices':int(len(d['ix']))}
            assert len(d['ix'])==len(d['rawIndex'])
            assert not set(d.files).intersection(['baseP','baseN'])
            detail['controls']=len(d['names'])
            if 'descriptors' in d:detail['responses']=json.loads(str(d['descriptors']))
            result['patches'].append(detail)
    for file in src.glob('*.npz'):
        if file.name=='grips.npz':continue
        assert (folder/file.name).read_bytes()==file.read_bytes(),file
    for audit in audits:
        parts={}
        for phase in ('film','bank','library'):
            for mode in ('old','new'):
                label=phase+'-'+mode
                file=W/'metrics'/f'{PREFIX}{audit}-{who}-{label}.npz'
                if not file.exists():continue
                with np.load(file) as d:
                    item=summary(d)
                item['source']=file.name
                parts[label]=item
        file=W/'metrics'/f'{PREFIX}{audit}-{who}-hands.json'
        if file.exists():parts['palms']=json.loads(file.read_text())
        result['audit'][audit]=parts
    output=W/'metrics'/f'{tag}-{who}-handoff.json'
    output.write_text(json.dumps(result,indent=2))
    print(output)


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('who',choices=SRC)
    arg.add_argument('trial')
    arg.add_argument('audits',nargs='+')
    arg.add_argument('--reference')
    o=arg.parse_args()
    manifest(o.who,o.trial,o.audits,o.reference)
