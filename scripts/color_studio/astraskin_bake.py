"""Build isolated atelier-compatible pigment/normal layers and optional proofs."""
import argparse
import gc
import re

from atelier import Layer, PAIR, W, Glb, install
from astraskin_seams import SOURCES
from astraskin_pigment import repair


def build(actor,options):
    src = SOURCES[actor]
    name = options.name
    assert re.fullmatch(r'skinAstra[A-Za-z0-9]+',name)
    L = Layer(actor,name,src)
    labels = {1:'Torso',2:'Arms and hands',3:'Legs and feet'}
    for i in ([2,3] if L.f else [1,2,3]):
        if i not in options.slots:continue
        if options.reuse:
            import cv2
            tile = W/'layers'/actor/options.reuse/f'{i:02}-color.png'
            bgr = cv2.imread(str(tile),cv2.IMREAD_UNCHANGED)
            assert bgr is not None
        else:
            bgr = repair(L,i,options.strength)
        L.add(i,'color',bgr,labels[i]+' · pigment')
        del bgr
        gc.collect()
        if options.relief:
            from astraskin_relief import relief
            n = relief(L,i)
            if n is not None:
                L.add(i,'normal',n,labels[i]+' · relief')
            del n
            gc.collect()
    L.save()
    del L
    gc.collect()
    if options.proof:
        # A true map-only comparison. Keep the exact source tangents, rig,
        # geometry, PBR factors, custom attributes and animation payloads.
        g = Glb(W/src/(actor+'.glb'))
        install(g,actor,name)
        (W/name).mkdir(exist_ok=True,parents=True)
        print(actor,g.save(W/name/(actor+'.glb')),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('actors', nargs='*', default=PAIR)
    p.add_argument('--strength',type=float,default=1.)
    p.add_argument('--slots',nargs='+',type=int,default=(1,2,3))
    p.add_argument('--proof',action='store_true')
    p.add_argument('--relief',action='store_true')
    p.add_argument('--reuse')
    o = p.parse_args()
    for actor in o.actors:
        build(actor,o)
