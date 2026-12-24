"""Compare Cycles proofs after confirming every material-only pose is identical."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from studio import PAIR, W


SHOTS = {
    'mr-color': {
        'body': ['cut6_0', 'forearm', 'legs'],
        'arms': ['cut3_0', 'elbow', 'oblique'],
        'legs': ['split', 'hamstring', 'calf'],
        'detail': ['hem', 'hemRear', 'knuckles'],
        'spine': ['spine', 'throat', 'underjaw', 'nape'],
    },
    'ms-color': {
        'body': ['elbow', 'knee', 'legs'],
        'arms': ['grasp', 'knuckles', 'back'],
        'legs': ['split', 'calf', 'hamstring'],
        'detail': ['wrist', 'rightArm', 'shin'],
        'neck': ['throat', 'underjaw', 'torso', 'nape'],
    },
}


def equal(left, right, key):
    a,b = (json.loads((loc / f'{key}.json').read_text()) for loc in (left, right))
    assert a == b, (key, [k for k in a if a[k] != b.get(k)])
    if key != 'rest':
        assert a['body']['degrees'][-1] < .001
    return a


def sheet(captions, rows, w=576, h=448):
    top,pad = 48,4
    result = Image.new('RGB', (2*w+pad, (h+pad)*rows+top-pad), '#20232b')
    ink = ImageDraw.Draw(result)
    font_path = Path('C:/Windows/Fonts/segoeui.ttf')
    font = ImageFont.truetype(str(font_path), 21) if font_path.exists() else ImageFont.load_default(size=20)
    for j,caption in enumerate(captions):
        ink.text((16+j*(w+pad),9),caption,fill='#f5f4f1',font=font)
    def put(im,j,row):
        result.paste(im.resize((w,h),Image.Resampling.LANCZOS),(j*(w+pad),top+row*(h+pad)))
    return result,put


def proof(left, right, keys, title, path):
    result,put = sheet([title+'    /    Original maps', title+'    /    Revised maps'],len(keys))
    summary = {}
    for row,key in enumerate(keys):
        pose = equal(left, right, key)
        arrays = []
        for j,loc in enumerate((left,right)):
            with Image.open(loc / f'{key}.png') as im:
                im = im.convert('RGB')
                assert im.size == (936,728), im.size
                arrays.append(np.asarray(im).astype(np.int16))
                put(im,j,row)
        diff = np.abs(arrays[1]-arrays[0])
        summary[key] = {
            'positions':pose['positions'], 'materials':pose['materials'], 'UV':pose['cornerUV'],
            'shadeGapDegrees':pose['body']['degrees'][-1],
            'meanAbs8BitRGB':round(float(diff.mean()),4),
            'pixelsOver3':int((diff.max(2)>3).sum()),
        }
    result.save(path)
    return summary


def trim(folder):
    """Separate comparison for the two additional seam and neck layers."""
    left = W/'skinAstraStrapSource/ms-color/lit'
    right = W/'skinAstraStrapTrim/ms-color/lit'
    if not left.is_dir() or not right.is_dir():
        return
    crops = {'throat':(356,105,932,489), 'strapTop':(257,247,641,503),
             'strapOther':(302,258,686,514), 'strapFront':(293,146,677,402),
             'strapSide':(293,146,677,402)}
    result,put = sheet(['Ms Color    /    Original neck and straps','Ms Color    /    Revised neck and straps'],
                       len(crops),w=576,h=384)
    for row,(key,crop) in enumerate(crops.items()):
        # Pose deltas are expected here. Only the neck motion changes.
        a,b = [json.loads((p/f'{key}.json').read_text()) for p in (left,right)]
        for k in ['vertices','triangles','cornerUV','vertexOrder','materials','body']:
            assert a[k]==b[k],(key,k)
        for j,p in enumerate((left,right)):
            with Image.open(p/f'{key}.png') as image:
                put(image.convert('RGB').crop(crop),j,row)
    result.save(folder/'ms-color-trim.png')


def build():
    folder = W/'skinAstraCompared'
    reports = {}
    for who in PAIR:
        left = W/'skinAstraBefore'/who/'lit'
        right = folder/who/'lit'
        source = equal(left,right,'rest')
        stats = {}
        for section,keys in SHOTS[who].items():
            title = who.replace('-',' ').title()
            stats.update(proof(left,right,keys,title,folder/f'{who}-{section}.png'))
        assert set(stats) == {p.stem for p in left.glob('*.png')} == {p.stem for p in right.glob('*.png')}
        reports[who] = dict(rest=source, matchedPairs=len(stats), frames=stats)
        print(who, len(stats), 'matching geometry and shading audits', flush=True)
    (folder/'summary.json').write_text(json.dumps(reports,indent=2))
    trim(folder)


if __name__ == '__main__':
    build()
