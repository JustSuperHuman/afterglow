"""Compare matching native side/back captures of the rejected and repaired model."""
import hashlib
import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/color-side-repair'
font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',26)
panel=700;header=58;gap=20
canvas=Image.new('RGB',(panel*2+gap*3,(panel+header)*2+gap*3),'#15181e')
draw=ImageDraw.Draw(canvas)
for row,(view,name) in enumerate([('right','Side'),('back','Back')]):
    for column,(label,title) in enumerate([('previous','Before'),('accepted','Repaired')]):
        path=ROOT/'native/artifacts/color-side-repair'/('native-'+label)/('raised-'+view+'.png')
        capture=Image.open(path).convert('RGB').resize((panel,panel),Image.Resampling.LANCZOS)
        x=gap+column*(panel+gap);y=gap+row*(panel+header+gap)
        draw.text((x+14,y+10),name+'  |  '+title,font=font,fill='#f2f5fa')
        canvas.paste(capture,(x,y+header))
canvas.save(OUT/'side-back-comparison.png')
model=OUT/'models/mr-color.glb'
manifest={'character':'mr-color','sha256':hashlib.sha256(model.read_bytes()).hexdigest(),'bytes':model.stat().st_size,
    'method':'preserved original topology and UVs; geometry-only anatomy fitting; reconstructed coherent skin substrate with original ink',
    'surface':json.loads((OUT/'mr-color/surface-manifest.json').read_text()),
    'invariants':json.loads((OUT/'audit/invariants-final.json').read_text()),
    'review':json.loads((OUT/'review/release-review.json').read_text())}
(OUT/'mr-color/final-manifest.json').write_text(json.dumps(manifest,indent=2))
print(OUT/'side-back-comparison.png')
print('FINAL_MODEL_SHA256',manifest['sha256'])
