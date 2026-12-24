"""Upper-body comparison sheets from the existing fitness-film renders, for QA."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
W=ROOT/'artifacts/color-refine'
OUT=W/'skinAstraRaisedQA'
OUT.mkdir(exist_ok=True)
def assemble():
    width,height=462,391
    sheet=Image.new('RGB',(4*width,2*height),(30,33,38))
    d=ImageDraw.Draw(sheet)
    for i,view in enumerate([2,3]):
        for j,frame in enumerate([34,59]):
            for k,release in enumerate(('strength101','film148')):
                path=W/'studio'/release/'mr-color'/'5-press'/str(view)/f'{frame:04d}.png'
                with Image.open(path) as im:
                    scale=im.width/864.
                    print(release,view,frame,im.size)
                    crop=im.crop([round(x*scale)for x in (201,391,663,754)])
                    top=((j*2+k)*width,i*height)
                    sheet.paste(crop.resize((width,height-28)),(top[0],top[1]+28))
                    d.text((top[0]+10,top[1]+6),f'{release}    camera {view}    frame {frame}',fill=(230,220,198))
    sheet.save(OUT/'mr-press-pairs.jpg',quality=97)
if __name__=='__main__':assemble()
