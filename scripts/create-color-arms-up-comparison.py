"""Compose matching native captures for review of the raised-arm revision."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]
PANEL=700
HEADER=58
GAP=20
font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',26)
for view,suffix in [('front','leftarm'),('oblique','leftarm-oblique')]:
    canvas=Image.new('RGB',(PANEL*2+GAP*3,(PANEL+HEADER)*2+GAP*3),'#15181e')
    draw=ImageDraw.Draw(canvas)
    for row,(character,name) in enumerate([('mr-color','Mr. Color'),('ms-color','Ms. Color')]):
        for column,(folder,label) in enumerate([('arms-up-before','Previous'),('arms-up-delivered','Raised-arm revision')]):
            path=ROOT/'native/artifacts'/('color-rig-'+folder)/f'{character}-overhead-1.3-{suffix}.png'
            capture=Image.open(path).convert('RGB').resize((PANEL,PANEL),Image.Resampling.LANCZOS)
            x=GAP+column*(PANEL+GAP);y=GAP+row*(PANEL+HEADER+GAP)
            draw.text((x+14,y+10),name+'  |  '+label,font=font,fill='#f2f5fa')
            canvas.paste(capture,(x,y+HEADER))
    output=ROOT/'artifacts/color-arms-up-v2'/f'comparison-{view}.png'
    canvas.save(output)
    print(output)
