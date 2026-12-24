"""Restore neutral morph defaults and record final reconstruction provenance."""
import hashlib,json,struct
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/color-reconstruction'
for character in ['mr-color','ms-color']:
    path=OUT/'models'/f'{character}.glb';blob=path.read_bytes();length=struct.unpack_from('<I',blob,12)[0]
    document=json.loads(blob[20:20+length]);changed=[]
    for mesh in document['meshes']:
        if mesh.get('weights'):
            changed.append({'mesh':mesh.get('name'),'oldWeights':mesh['weights']})
            mesh['weights']=[0]*len(mesh['weights'])
    for node in document['nodes']:
        if node.get('weights'):node['weights']=[0]*len(node['weights'])
        if node.get('name')=='Body':
            node.setdefault('extras',{})['afterglow_shoulder_source']='JustImagine T-pose -> Tripo 3.1 sculpt -> continuous torso graft'
            node['extras']['afterglow_reconstruction']='color-shoulders-v1'
    if character=='ms-color':
        for material in document.get('materials',[]):
            if material.get('name')=='Reconstructed MsColor neck skin':
                material['pbrMetallicRoughness']['baseColorFactor']=[.246201,.097587,.046665,1]
                material.setdefault('extras',{})['afterglow_pbr']=True
    encoded=json.dumps(document,separators=(',',':')).encode();encoded+=b' '*((-len(encoded))%4)
    remainder=blob[20+length:];output=struct.pack('<4sII',b'glTF',2,20+len(encoded)+len(remainder))+struct.pack('<I4s',len(encoded),b'JSON')+encoded+remainder
    temporary=path.with_suffix('.tmp');temporary.write_bytes(output);temporary.replace(path)
    report={'character':character,'sha256':hashlib.sha256(output).hexdigest(),'bytes':len(output),'neutralMorphDefaults':changed,
            'sourceUnmodified':True,'references':'JustImagine','reconstruction':'Tripo 3.1 detailed',
            'graftReport':json.loads((OUT/character/'graft-report.json').read_text()),
            'polishReport':json.loads((OUT/character/'polish-report.json').read_text())}
    (OUT/character/'final-manifest.json').write_text(json.dumps(report,indent=2))
    print('FINALIZED',character,report['bytes'],report['sha256'])
