"""Dump each version's skin maps at 2048 side by side. python maps.py <who> tag tag ..."""
import sys, numpy as np, cv2
from pathlib import Path
sys.path.insert(0, 'scripts')
from color_glb import Glb
B = Path('artifacts/color-best')
def image(g, tex):
    j = g.gltf; im = j['images'][j['textures'][tex].get('source', j['textures'][tex].get('extensions', {}).get('EXT_texture_webp', {}).get('source'))]
    return g.view_bytes(im['bufferView'])
if __name__ == '__main__':
    who = sys.argv[1]
    for t in sys.argv[2:]:
        g = Glb(str(B / 'versions' / t / f'{who}.glb')); j = g.gltf; out = B / 'maps' / who / t; out.mkdir(parents=True, exist_ok=True)
        for m in j['materials']:
            p = m['pbrMetallicRoughness']; n = m['name'].replace(' ', '_')
            for k, x in (('color', p.get('baseColorTexture')), ('rough', p.get('metallicRoughnessTexture')), ('normal', m.get('normalTexture'))):
                if x is None: continue
                im = cv2.imdecode(np.frombuffer(image(g, x['index']), 'u1'), -1); cv2.imwrite(str(out / f'{n}.{k}.png'), im)
                print(t, n, k, im.shape, 'scale', x.get('scale'), 'rf', p.get('roughnessFactor'), 'ext', list(m.get('extensions', {}).keys()))
