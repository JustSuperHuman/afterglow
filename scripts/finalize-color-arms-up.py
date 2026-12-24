"""Validate the delivered raised-arm assets and save their reproducible provenance."""
import hashlib
import json
import struct
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/color-arms-up-v2'
for character in ['mr-color','ms-color']:
    path=OUT/'models'/f'{character}.glb'
    blob=path.read_bytes();length=struct.unpack_from('<I',blob,12)[0]
    document=json.loads(blob[20:20+length])
    body=next(node for node in document['nodes'] if node.get('name')=='Body')
    if body.get('extras',{}).get('afterglow_reconstruction')!='color-arms-up-v2':
        raise RuntimeError('Missing runtime reconstruction metadata')
    names=document['meshes'][body['mesh']].get('extras',{}).get('targetNames',[])
    if not {'ArmRaiseLeft','ArmRaiseRight','BlinkLeft','BlinkRight','Smile'}.issubset(names):
        raise RuntimeError('Missing body or facial corrective shapes')
    for node in document['nodes']:
        if node.get('weights'):node['weights']=[0]*len(node['weights'])
    for mesh in document['meshes']:
        if mesh.get('weights'):mesh['weights']=[0]*len(mesh['weights'])
    encoded=json.dumps(document,separators=(',',':')).encode()
    encoded+=b' '*((-len(encoded))%4)
    remaining=blob[20+length:]
    output=struct.pack('<4sII',b'glTF',2,20+len(encoded)+len(remaining))+struct.pack('<I4s',len(encoded),b'JSON')+encoded+remaining
    temporary=path.with_suffix('.tmp');temporary.write_bytes(output);temporary.replace(path)
    manifest={'character':character,'sha256':hashlib.sha256(output).hexdigest(),'bytes':len(output),
        'references':{view:str(OUT/character/f'{view}.png') for view in ['front','back','right']},
        'geometry':'Tripo 3.1 detailed raised-arm multiview',
        'merge':json.loads((OUT/character/'merge-report.json').read_text()),
        'texture':json.loads((OUT/character/'texture-report.json').read_text()),
        'correctiveSmoothing':json.loads((OUT/character/'corrective-report.json').read_text())}
    (OUT/character/'final-manifest.json').write_text(json.dumps(manifest,indent=2))
    print('FINAL_ARMS_UP',character,len(output),manifest['sha256'],flush=True)
