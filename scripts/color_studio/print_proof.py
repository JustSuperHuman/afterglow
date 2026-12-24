"""Native-resolution paired photographs and an overview for each texture set.
Both sides of each card use the same projection, light positions and exposure.
"""
from rushes import *
from setlist import label_for
import argparse
from PIL import PngImagePlugin
ORDER=['portrait','eyes','profile','chest','arm','waist','hand','foot']
HEAD=['Portrait','Eyes and skin','Profile','Shoulders and chest','Upper arm','Waist and fabric','Hand','Foot']
GOLD='#FFCF32'
LIGHT='#F7F9FF'
MUTE='#B7C3D3'
BG='#10161F'
SIDE=1360
GAP=8
PAD=36
TOP=168
WIDE=2*SIDE+GAP+2*PAD
STRIP=112

def read(who,version,key):
    path=W/'look'/(version+'@print')/(who+'-'+key+'.png')
    with Image.open(path) as im:
        assert im.size==(SIDE,SIDE),im.size
        return im.convert('RGB')

def title(im,who,name,index='',total=0):
    d=ImageDraw.Draw(im)
    brand(im,PAD+2,28,74,GOLD)
    words(d,PAD+112,43,label_for(who).upper(),29,GOLD,'SemiBold')
    words(d,PAD+109,98,name,61,LIGHT,'SemiBold')
    if total:words(d,WIDE-PAD-5,91,f'{index:02d} / {total:02d}',43,MUTE,'Medium','rm')
    else:words(d,WIDE-PAD-5,93,'TEXTURE STUDY',32,MUTE,'SemiBold','rm')
    return d

def label(d,left,y,side):
    d.rounded_rectangle((left,y-6,left+58,y+6),6,fill=GOLD if side else MUTE)
    words(d,left+80,y,'Updated' if side else 'Original',42,LIGHT,'Medium')

def pair(who,version,i,folder):
    im=Image.new('RGB',(WIDE,TOP+SIDE+STRIP),BG)
    d=title(im,who,HEAD[i],i+1,len(ORDER))
    for j,v in enumerate(['original',version]):
        x=PAD+j*(GAP+SIDE)
        pic=read(who,v,ORDER[i])
        im.paste(pic,(x,TOP))
        label(d,x,TOP+SIDE+STRIP//2,j)
        # Assert no resampling or changes to pixels in the matched photographs.
        assert np.array_equal(np.asarray(pic),np.asarray(im.crop((x,TOP,x+SIDE,TOP+SIDE))))
    metadata=PngImagePlugin.PngInfo()
    metadata.add_text('Description',f'{label_for(who)}. Original and updated at identical scale. {HEAD[i]}.')
    path=folder/f'{i+1:02d} {HEAD[i]}.png'
    im.save(path,pnginfo=metadata,compress_level=4)
    print(who,path.name,flush=True)

def overview(who,version):
    band=581
    im=Image.new('RGB',(WIDE,TOP+SIDE+STRIP+band+PAD),BG)
    d=title(im,who,'Skin and materials')
    for j,v in enumerate(['original',version]):
        x=PAD+j*(GAP+SIDE)
        pic=read(who,v,'portrait')
        im.paste(pic,(x,TOP))
        label(d,x,TOP+SIDE+STRIP//2,j)
        y=TOP+SIDE+STRIP
        a=read(who,v,'eyes')
        b=read(who,v,'chest' if who=='mr-color' else 'waist')
        k=845
        ax=round((SIDE-k)/2.)
        ay=round((SIDE-band)/2.)
        im.paste(a.crop((ax,ay,ax+k,ay+band)),(x,y))
        rest=SIDE-k-GAP
        if who=='mr-color':
            bx=359;by=165
        else:
            bx=634;by=433
        im.paste(b.crop((bx,by,bx+rest,by+band)),(x+k+GAP,y))
    path=DEST/(label_for(who)+' - Texture comparison.png')
    im.save(path,compress_level=5)
    print('overview',path,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('version')
    parser.add_argument('--who',choices=PAIR)
    parser.add_argument('--cover',action='store_true')
    parser.add_argument('--only',nargs='+',choices=ORDER)
    parser.add_argument('--skip-cover',action='store_true')
    opt=parser.parse_args()
    for who in ([opt.who] if opt.who else PAIR):
        folder=DEST/'Texture details'/label_for(who)
        folder.mkdir(parents=True,exist_ok=True)
        if not opt.skip_cover:overview(who,opt.version)
        if opt.cover:continue
        for i,key in enumerate(ORDER):
            if opt.only and key not in opt.only:continue
            pair(who,opt.version,i,folder)
