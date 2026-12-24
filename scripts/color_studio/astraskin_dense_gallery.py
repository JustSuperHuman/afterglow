"""Secondary lit texture checks, preserving source pixels on the face plate."""
from astraskin_dense_review import *
def gallery(who):
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',14)
    def grid(tile,size,suffix):
        tw,th=tile
        columns,rows=size
        out=Image.new('RGB',(tw*columns,(th+24)*rows),'#182029')
        ink=ImageDraw.Draw(out)
        def place(i,im,caption):
            x=i%columns*tw
            y=i//columns*(th+24)
            ink.text((x+7,y+1),caption,fill='#DEE8F1',font=font)
            out.paste(im.resize((tw,th),Image.Resampling.LANCZOS),(x,y+24))
        return place,lambda:out.save(CHECK/f'{who}-{suffix}.jpg',quality=96,subsampling=0)
    place,save=grid((241,428),(5,3),'body')
    for ix,move in enumerate(programs[who]):
        for k,(j,pose) in enumerate([(0,0),(2,59),(3,89)]):
            f=source(who,ix,move,j,pose)
            with Image.open(f) as image:
                place(ix+k*5,image,f'{move.title}   /   {j+1}   ·   {pose:03d}')
    save()
    place,save=grid((451,351),(3,5),'arms')
    for ix,path in enumerate(sorted((W/'studio/armMaster32'/who).glob('*'))):
        if not path.is_dir():continue
        for j,r in enumerate([0,59,92]):
            file=path/f'{r:04d}.png'
            if not file.exists():continue
            with Image.open(file) as image:place(ix*3+j,image,f'Angle {path.name}    ·    {r:03d}')
    save()
    place,save=grid((262,298),(5,3),'faces')
    for ix,move in enumerate(programs[who]):
        with Image.open(CHECK/f'{who}-{move.slug}.png') as image:
            for k,(j,x) in enumerate([(0,0),(1,1),(2,3)]):
                left=x*341+50
                top=j*422+79
                face=image.crop((left,top,left+235,top+267))
                place(ix+k*5,face,f'{move.title}   /   {x+1}')
    save()
if __name__=='__main__':
    for who in PAIR:
        build(Model(who,CAST[who],weld=False),[0,59,103])
        gc.collect()
        gallery(who)
