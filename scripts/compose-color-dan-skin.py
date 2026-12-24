"""Mr. Color v3, step 3b (system Python): clean skin for the Body and Arm tiles.

The reviewed side-repair atlases (no flank stripes, no Body/Arm colour edge) carry the old tattoo ink. After both are
transferred to the v3 layout, the old ink is divided out; under dense ink, where that division is unreliable, the
transferred source albedo is used instead, matched to the repaired skin tone. The result is the v3 base map, and the
repaired normal map is the v3 normal map. Tattoos stay a separate multiply layer
(scripts/apply-color-dan-tattoos.py), as in the original build.

    python scripts/compose-color-dan-skin.py
"""
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'artifacts/mr-color-dan-rebuild/tex'
TEX3 = ROOT / 'assets/characters/mr-color/hybrid/tex_v3'
keep = WORK / 'source-base'                            # transferred source albedo and normals (see run-color-dan-pipeline.py)
for tile in ('Body', 'Arm'):
    rep = np.asarray(Image.open(WORK / f'MrColor-{tile}-seamless.png').convert('RGB')).astype(np.float32) / 255
    ink = np.asarray(Image.open(WORK / f'old-ink/{tile}_tattoo.png').convert('RGB')).astype(np.float32) / 255
    src = np.asarray(Image.open(keep / f'{tile}_base.png').convert('RGB')).astype(np.float32) / 255
    clean = rep / np.maximum(ink, 1e-3)
    bare = ink.min(2) > 0.98
    gain = np.median(rep[bare] / np.maximum(src[bare], 1e-3), axis=0)
    w = np.clip((ink.min(2) - 0.55) / 0.35, 0, 1); w = (w * w * (3 - 2 * w))[..., None]
    skin = np.clip(w * clean + (1 - w) * src * gain, 0, 1)
    Image.fromarray(np.round(skin * 255).astype(np.uint8)).save(TEX3 / f'{tile}_base.png', compress_level=6)
    nrm = Image.open(WORK / f'MrColor-{tile}-side-normals.png').convert('RGB')
    nrm.save(TEX3 / f'{tile}_nrm.png', compress_level=6)
    print(f'{tile}: skin from the repaired atlas on {100 * float((w[..., 0] > .5).mean()):.1f}% of texels, tone gain {np.round(gain, 3).tolist()}')
print('SKIN DONE')
