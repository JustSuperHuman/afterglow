"""Resumable Tripo reconstruction of the reviewed JustImagine T-pose references.

Run with uv run --with requests python scripts/generate-color-tripo-donors.py.
Paid generation task IDs are recorded before polling; reruns resume those IDs.
"""
import hashlib
import json
import shutil
import sys
import time
from urllib.parse import urlsplit
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'assets/characters/mr-color/scripts'))
import tripo

OUT = ROOT / 'artifacts/color-reconstruction'
STATE = OUT / 'tripo-state.json'
JI = Path.home() / '.bro/justimagine/JustSomethin/Arm reconstruction'
state = json.loads(STATE.read_text()) if STATE.exists() else {}

def save():
    temporary = STATE.with_suffix('.tmp')
    temporary.write_text(json.dumps(state, indent=2))
    temporary.replace(STATE)

for character in ['mr-color', 'ms-color']:
    entry = state.setdefault(character, {})
    target = OUT / character
    target.mkdir(parents=True, exist_ok=True)
    for view in ['front', 'back']:
        key = view + '_file'
        if key not in entry:
            files = sorted((JI / character / view).glob('*.png'))
            if not files:
                raise RuntimeError(f'Missing reviewed JustImagine reference: {character}/{view}')
            file = target / (view + '.png')
            shutil.copy2(files[-1], file)
            entry[key] = str(file)
            entry[view + '_source'] = str(files[-1])
            entry[view + '_sha256'] = hashlib.sha256(file.read_bytes()).hexdigest()
            save()
        key = view + '_token'
        if key not in entry:
            entry[key] = tripo.upload(entry[view + '_file'])
            save()
    if 'task_id' not in entry:
        payload = {'inputs': [{v: entry[v + '_token']} for v in ['front', 'back']],
                   'model': 'P2-20260801', 'quad': True, 'face_limit': 25000,
                   'texture': True, 'pbr': True, 'texture_quality': 'detailed',
                   'texture_alignment': 'original_image', 'auto_size': True,
                   'model_seed': 2048}
        entry['payload'] = payload
        entry['task_id'] = tripo.create('generation/multiview-to-model', payload)
        save()
        print('SUBMITTED', character, entry['task_id'], flush=True)

while True:
    pending = False
    for character, entry in state.items():
        if entry.get('downloaded'):
            continue
        result = tripo.task(entry['task_id'])
        entry['result'] = result
        save()
        print(character, result.get('status'), result.get('progress'), flush=True)
        if result.get('status') == 'success':
            output = result['output']
            entry['downloads'] = {}
            for key in ['model_url', 'rendered_image_url']:
                if output.get(key):
                    suffix = Path(urlsplit(output[key]).path).suffix if key == 'model_url' else '.png'
                    filename = OUT / character / ('tripo-donor' + suffix)
                    tripo.download(output[key], filename)
                    entry['downloads'][key] = str(filename)
            entry['downloaded'] = True
            save()
        elif result.get('status') in ['failed', 'cancelled', 'banned', 'expired', 'unknown']:
            raise RuntimeError(f'{character}: {result}')
        else:
            pending = True
    if not pending:
        break
    time.sleep(8)
print('DONORS_READY', json.dumps({c:e.get('downloads') for c,e in state.items()}), flush=True)
