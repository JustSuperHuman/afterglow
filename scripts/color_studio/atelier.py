"""Reproducible GLB texture layers. Keep the output self-contained and leave originals alone."""
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from studio import W,ROOT,Model,PAIR,step,norm
from color_tangents import tangents
from color_finish import put
from atlas_inventory import load
from color_glb import Glb

cv2.setNumThreads(6)

def color(x):
    return np.clip(np.rint(x),0,255).astype('uint8')

def mix(a,b,t):
    return a+(b-a)*t

def bell(t,width=1.):
    return np.exp(-np.square(t/width))

def normal(height,strength=1.,wrap=False):
    """GLB normal from height in texels. v grows down on the stored map."""
    h=np.asarray(height,'f')
    if wrap: h=np.pad(h,1,'wrap')
    x=cv2.Sobel(h,cv2.CV_32F,1,0,ksize=3,scale=-strength/8.)
    y=cv2.Sobel(h,cv2.CV_32F,0,1,ksize=3,scale=strength/8.)
    q=127.5/np.sqrt(1+x*x+y*y)
    v=color(np.stack([127.5+q,127.5+q*y,127.5+q*x],2))
    if wrap: return v[1:-1,1:-1].copy()
    return v

def blur(a,sig):
    return cv2.GaussianBlur(a,(0,0),sig)

def sample(img,uv):
    h,w=img.shape[:2]
    return img[(uv[...,1]*h).astype(int)%h,(uv[...,0]*w).astype(int)%w]

def prim(g,i):
    return next(p for m in g.gltf['meshes'] for p in m['primitives'] if p['material']==i)

def data(g,index,offset=None):
    pr=prim(g,index)
    a=pr['attributes']
    uv=g.accessor(a['TEXCOORD_0']).astype('f')
    uv[:,0]-=(index if index<5 else 0.) if offset is None else offset
    return g.accessor(a['POSITION'])*1000.,uv,g.accessor(pr['indices']).astype('i').reshape(-1,3)

class Layer:
    def __init__(self,who,name,body='baseline'):
        self.who=who
        self.f=who==PAIR[1]
        self.base=Model(who,body,weld=False)
        self.g=self.base.g
        self.source=Glb(W/'original'/(who+'.glb'))
        self.folder=W/'layers'/who/name
        self.folder.mkdir(exist_ok=True,parents=True)
        self.items=[]
    def add(self,mat,kind,img,label,scale=None):
        assert img.dtype=='uint8'
        tile=f'{mat:02}-{kind}'
        ok=cv2.imwrite(str(self.folder/(tile+'.png')),img,[cv2.IMWRITE_PNG_COMPRESSION,4,cv2.IMWRITE_PNG_STRATEGY,cv2.IMWRITE_PNG_STRATEGY_FILTERED])
        assert ok
        self.items.append(dict(file=tile+'.png',label=label,mat=mat,kind=kind,scale=scale))
        print(self.who,label,img.shape,round((self.folder/(tile+'.png')).stat().st_size/1048576,2),'MiB',flush=True)
    def update(self,mat,**props):
        self.items.append(dict(mat=mat,props=props))
    def link(self,mat,kind,other):
        self.items.append(dict(mat=mat,kind=kind,other=other))
    def part(self,mat,**arrays):
        fname=f'part-{mat:02}.npz'
        np.savez(self.folder/fname,**arrays)
        self.items.append(dict(mat=mat,part=fname))
    def triple(self,mat,label,n,b,r,scale):
        self.add(mat,'color',b,label+' · pigment')
        self.add(mat,'normal',n,label+' · relief',scale)
        self.add(mat,'rough',r,label+' · microsurface')
    def save(self):
        (self.folder/'layer.json').write_text(json.dumps(self.items,indent=1))
    def source_triple(self,i):
        return (load(self.source,3*i+k)for k in range(3))

def target(mat,kind):
    metal=mat['pbrMetallicRoughness']
    return {'color':(metal,'baseColorTexture'),'rough':(metal,'metallicRoughnessTexture'),
            'normal':(mat,'normalTexture'),'occlusion':(mat,'occlusionTexture')}[kind]

def install(g,who,layer):
    folder=W/'layers'/who/layer
    gl=g.gltf
    for item in json.loads((folder/'layer.json').read_text()):
        mat=gl['materials'][item['mat']]
        if 'part' in item:
            pr=prim(g,item['mat'])
            patch=np.load(folder/item['part'])
            for attr,arr in patch.items():
                if attr=='reverse':
                    f=g.accessor(pr['indices']).reshape(-1,3)
                    component=gl['accessors'][pr['indices']]['componentType']
                    pr['indices']=put(g,f[:,[0,2,1]].ravel(),component)
                    for layer in [pr['attributes'],*pr.get('targets',[])]:
                        if 'NORMAL' in layer:layer['NORMAL']=put(g,-g.accessor(layer['NORMAL']))
                    continue
                if attr=='separate':
                    for name in ['color','rough','normal']:
                        h,k=target(mat,name);h.pop(k,None)
                    continue
                pr['attributes'][attr]=put(g,arr,bounds=attr=='POSITION')
            continue
        if 'props' in item:
            for key,value in item['props'].items():
                if key=='spec':
                    if 'KHR_materials_specular' not in gl.setdefault('extensionsUsed',[]):gl['extensionsUsed'].append('KHR_materials_specular')
                    mat.setdefault('extensions',{})['KHR_materials_specular']={'specularFactor':value}
                    mat['extras']['afterglow_specular_strength']=value
                elif key in ('roughnessFactor','baseColorFactor','metallicFactor'):
                    mat['pbrMetallicRoughness'][key]=value
                elif key=='extras':mat['extras'].update(value)
                else:mat[key]=value
            continue
        holder,key=target(mat,item['kind'])
        if 'other' in item:
            h,k=target(gl['materials'][item['other']],item['kind'])
            holder[key]=h[k].copy()
            continue
        if key not in holder:
            ix=len(gl['textures'])
            gl['textures'].append({'source':len(gl['images'])})
            gl['images'].append({})
            holder[key]={'index':ix}
        ix=holder[key]['index']
        desc=gl['images'][gl['textures'][ix]['source']]
        desc.update(name=item['label'],bufferView=g.add_view((folder/item['file']).read_bytes()),mimeType='image/png')
        if item.get('scale')!=None:holder[key]['scale']=item['scale']

def prune(g):
    gl=g.gltf
    used=set()
    def walk(d):
        for k,v in d.items():
            if isinstance(v,dict):
                if k.endswith('Texture') and 'index' in v:yield v
                else:yield from walk(v)
    references=[r for m in gl['materials'] for r in walk(m)]
    ids=sorted(set(r['index'] for r in references))
    for r in references:r['index']=ids.index(r['index'])
    gl['textures']=[gl['textures'][i] for i in ids]
    ids=sorted(set(t['source'] for t in gl['textures']))
    for t in gl['textures']:t['source']=ids.index(t['source'])
    gl['images']=[gl['images'][i] for i in ids]

def compose(who,source,dest,layers):
    assert source!=dest
    g=Glb(W/source/(who+'.glb'))
    # For comparison photography only. The original rig is left entirely intact.
    # Register the textured band on its revised UVs so all three shots match.
    if source=='original':
        base=Glb(W/'baseline'/(who+'.glb'))
        if who==PAIR[0]:
            attr='TEXCOORD_0'
            uv=base.accessor(prim(base,13)['attributes'][attr])
            prim(g,13)['attributes'][attr]=put(g,uv)
        import copy
        for i,mat in enumerate(g.gltf['materials']):
            ref=copy.deepcopy(base.gltf['materials'][i])
            for kind in ('color','rough','normal'):
                h,k=target(ref,kind)
                if k in h and h[k]['index']>=len(g.gltf['textures']):del h[k]
            g.gltf['materials'][i]=ref
        del base
    for layer in layers:
        if layer.startswith('mr:') or layer.startswith('ms:'):
            if not layer.startswith(who[:2]):continue
            layer=layer[3:]
        install(g,who,layer)
    prune(g)
    tangents(g)
    for mat in g.gltf['materials']:
        ext=mat.get('extensions',{}).get('KHR_materials_specular')
        if ext:mat['extras']['afterglow_specular_strength']=ext['specularFactor']
    (W/dest).mkdir(exist_ok=True,parents=True)
    print(who,g.save(W/dest/(who+'.glb')),flush=True)

if __name__=='__main__':
    who,source,dest,*layers=sys.argv[1:]
    for name in PAIR if who=='pair' else (who,):
        compose(name,source,dest,layers)
