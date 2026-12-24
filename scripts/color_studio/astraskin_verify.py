"""Read-only audits of an atelier layer and its texture-only GLB proofs."""
import argparse
import hashlib
import json
import re
from contextlib import redirect_stdout
from io import StringIO

import numpy as np

from atelier import Glb, PAIR, W, target
from astraskin_seams import SOURCES, read, stats
from field import atlas
from silk import pigment
from astraskin_surface import transfer


def same_payload(a,b):
    for key in ('materials','animations','meshes','nodes','skins','textures','scenes'):
        assert a.gltf.get(key)==b.gltf.get(key),key
    assert len(a.gltf['accessors'])==len(b.gltf['accessors'])
    def canonical(g):
        packed = []
        for acc in g.gltf['accessors']:
            entry = json.loads(json.dumps(acc))
            for d in [entry,*([entry['sparse'][key] for key in ('indices','values')] if 'sparse' in entry else [])]:
                if 'bufferView' in d:
                    d['bufferView'] = hashlib.sha256(g.view_bytes(d['bufferView'])).hexdigest()
            packed.append(entry)
        return packed
    assert canonical(a)==canonical(b),'altered mesh or animation buffer'
    return len(a.gltf['accessors'])


def decoded(g,i):
    return g.view_bytes(g.gltf['images'][i]['bufferView'])


def image_id(g,slot,kind):
    m,k = target(g.gltf['materials'][slot],kind)
    return g.gltf['textures'][m[k]['index']]['source']


def texture_stats(a,b,actor,slot):
    female = actor==PAIR[1]
    xyz,valid = atlas(a,slot,4096)
    src = pigment(a,slot)
    out = pigment(b,slot)
    assert src.shape==out.shape==(4096,4096,3)
    before = pigment(a,slot,'normal')
    after = pigment(b,slot,'normal')
    assert before.shape==after.shape==src.shape
    c = np.any(out!=src,axis=-1)
    n = np.any(before!=after,axis=-1)
    edited = (c|n)&(valid>0)
    assert np.any(edited)
    x,y,z = xyz.transpose(2,0,1)
    rough = pigment(a,slot,'rough')[...,1]
    info = dict(color=int(np.sum(c&(valid>0))),normal=int(np.sum(n&(valid>0))),
                surfaceTexels=int(valid.sum()))
    if not female:
        ink = transfer(slot)
        assert not np.any((c|n)&ink), 'artist transfer changed'
        info['preservedInk'] = int(np.sum(ink&(valid>0)))
        info['preservedInkIncludingGutters'] = int(np.sum(ink))
    # A few skin pores share the fabric's roughness. Require the original
    # chroma and value of exposed skin before accepting a rough texel.
    skin = (src[...,2]>=170)&(src[...,2].astype('i')-src[...,1]>42)&(src[...,0]>74)
    if slot==1:
        cloth = (y<1040.)&(((rough>166)&~skin)|(src[...,2]<100))
        front = (z>65.)&(y>1240.)
        hair = (abs(x+4.)<60.)&(z>90.)&(y<1250.)
        assert not np.any(edited&(front|hair)),'chest or central hair field changed'
        # Measure the shadowing signal encoded in normal maps independently
        # of the other geometry pass and the albedo response.
        posterior = ((abs(x+4.)<22.)&(z<-32.)&(y>1070.)&(y<1300.)&(valid>0))
        def rms(img):
            raw = img[posterior].astype('f')-127.5
            v = raw[:,1:]/np.maximum(raw[:,:1],29.)
            return round(float(np.sqrt(np.mean(v*v))),5)
        info['lumbarRmsSlope'] = [rms(before),rms(after)]
    elif slot==2:
        cloth = (abs(x)<315.) & (y>1400.) if female else np.zeros_like(edited)
    elif slot==3:
        cloth = (y>743.)&(((rough>164)&~skin)|((src[...,2]<85)&(src[...,0]>=src[...,2])))
        if not female:
            # Pinholes on the skin, 3 and 8 mm below the right cuff. Verify
            # the exact three source samples before accepting their repair.
            for u,v,pixel in ((1233,184,[66,70,66]),(1234,185,[74,72,53]),(1220,203,[76,75,58])):
                assert src[v,u].tolist()==pixel and rough[v,u]==128 and out[v,u,2]>185
                cloth[v,u] = False
    assert not np.any(edited&cloth),('garment changed',actor,slot,int(np.sum(edited&cloth)))
    if female:
        q = (abs(abs(x)-474.)<32.)&(z<-12.) if slot==2 else (abs(y-489.)<44.)&(z>71.)
        q &= valid>0
        info['jointMedianRawRgb'] = np.median(src[q],axis=0)[::-1].tolist()
        info['jointMedianNewRgb'] = np.median(out[q],axis=0)[::-1].tolist()
    values = after[n].astype('f')/127.5-1.
    assert np.abs(np.linalg.norm(values,axis=1)-1.).max() < .008
    return info


def compare(actor,name):
    path = W/'layers'/actor/name
    a = Glb(W/SOURCES[actor]/(actor+'.glb'))
    b = Glb(W/name/(actor+'.glb'))
    items = json.loads((path/'layer.json').read_text())
    allowed = set()
    for item in items:
        assert item['kind'] in ('normal','color') and item.get('scale') is None
        assert item['mat'] in ((2,3) if actor==PAIR[1] else (1,2,3))
        i = image_id(b,item['mat'],item['kind'])
        assert decoded(b,i)==(path/item['file']).read_bytes()
        allowed.add(i)
    assert len(a.gltf['images'])==len(b.gltf['images'])
    for i in range(len(a.gltf['images'])):
        if i not in allowed:assert decoded(a,i)==decoded(b,i),('other image changed',i)
    info = dict(actor=actor,layer=name,source=SOURCES[actor],unchangedAccessors=same_payload(a,b),
                unchangedImages=len(a.gltf['images'])-len(allowed),maps={})
    for slot in sorted({item['mat'] for item in items}):
        info['maps'][slot] = texture_stats(a,b,actor,slot)
        print(actor,'tile',slot,info['maps'][slot],flush=True)
    for stage,g in [('before',a),('after',b)]:
        with redirect_stdout(StringIO()):
            info[stage] = stats(read(g),actor==PAIR[1])
    for area in ('back','arm','leg','leg joining torso','hand','foot'):
        print(actor,area,*(info[step][area]['degrees'] for step in ('before','after')),
              'deltaE',*(info[step][area]['deltaE'] for step in ('before','after')),flush=True)
    return info


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('actors',nargs='*',default=PAIR)
    opt = p.parse_args()
    assert re.fullmatch(r'skinAstra[A-Za-z0-9]+',opt.name)
    for actor in opt.actors:
        report = compare(actor,opt.name)
        (W/opt.name/(actor+'-verification.json')).write_text(json.dumps(report,indent=2))
        print('PASS',actor,report['unchangedAccessors'],'unchanged mesh/animation accessors',flush=True)
