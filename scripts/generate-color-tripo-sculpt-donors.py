"""Persisted high-detail Tripo donors; resume existing jobs without resubmission."""
import json
import sys
from pathlib import Path
from urllib.parse import urlsplit

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/color-reconstruction'
sys.path.insert(0,str(ROOT/'assets/characters/mr-color/scripts'))
import tripo
file=OUT/'tripo-sculpt-state.json'
state=json.loads(file.read_text()) if file.exists() else {}
inputs=json.loads((OUT/'tripo-state.json').read_text())
def save():
    tmp=file.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2));tmp.replace(file)
for character in ['mr-color','ms-color']:
    entry=state.setdefault(character,{})
    if 'task_id' not in entry:
        entry['payload']={'inputs':[{v:inputs[character][v+'_token']} for v in ['front','back']],
            'model':'v3.1-20260211','texture':False,'pbr':False,'geometry_quality':'detailed',
            'face_limit':200000,'auto_size':True,'model_seed':2048}
        entry['task_id']=tripo.create('generation/multiview-to-model',entry['payload']);save()
        print('SCULPT_SUBMITTED',character,entry['task_id'],flush=True)
for character,entry in state.items():
    if entry.get('downloaded'):continue
    result=tripo.wait(entry['task_id'],log=lambda s:print(s,flush=True));entry['result']=result;save()
    if result.get('status')!='success':raise RuntimeError(f'{character}: {result}')
    url=result['output']['model_url'];target=OUT/character/('tripo-sculpt'+Path(urlsplit(url).path).suffix)
    tripo.download(url,target);entry.update(file=str(target),downloaded=True);save()
    print('SCULPT_READY',character,str(target),flush=True)
