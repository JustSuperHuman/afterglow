"""Matched geometry and material review of a new posterior-fold candidate."""
import astraskin_raised_audit as audit
import astraskin_raised_views as views
from astraskin_raised_views import *
from PIL import Image, ImageDraw

def plate(tag,out):
    w,h=441,405
    im=Image.new('RGB',(4*w,2*h),(37,30,24))
    d=ImageDraw.Draw(im)
    for i,cam in enumerate([2,3]):
        for j,frame in enumerate([34,59]):
            for k,version in enumerate(['148',tag]):
                path=W/'studio'/('film'+version)/'mr-color/5-press'/str(cam)/f'{frame:04d}.png'
                if not path.exists():continue
                with Image.open(path)as a:
                    s=a.width/864.
                    tile=a.crop([round(x*s)for x in (212,379,653,756)]).resize((w,h-28),Image.Resampling.LANCZOS)
                    xy=(w*(2*j+k),i*h)
                    im.paste(tile,(xy[0],xy[1]+28))
                    d.text((xy[0]+8,xy[1]+6),f'film{version}    camera {cam}   {frame}',fill=(232,213,183))
    im.save(out/'mr-press-pairs.jpg',quality=97)
def run(tag,who,aa,cached):
    folder=W/('skinAstraRaised'+tag)
    folder.mkdir(exist_ok=True)
    audit.OUT=views.OUT=folder
    plate(tag,folder)
    for actor in who:
        if not cached:
            audit.capture(Model(actor,'raised'+tag),tag='high'+tag)
            gc.collect()
        p=audit.read(actor)
        audit.OUT=OUT
        prior=audit.read(actor)
        audit.OUT=folder
        assert np.array_equal(p.f,prior.f) and np.array_equal(p.uv,prior.uv)
        print('same topology',actor,'base changes mm',np.round(size(p.b-prior.b).max(),5),
              'sans patch change',np.round(size(p.q0-prior.q0).max(),4),flush=True)
        p.q0=prior.q;p.nb=prior.n
        p.support|=prior.support
        move='press' if actor==PAIR[0]else'arnold'
        tex=views.maps(actor)
        views.around(p,tex,move,aa)
        views.paired(p,tex,move,aa)
        audit.report(p)
        del p,prior,tex
        gc.collect()
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tag')
    ap.add_argument('--who',nargs='+',choices=PAIR,default=PAIR)
    ap.add_argument('--cached',action='store_true')
    ap.add_argument('--aa',type=int,default=2)
    run(**vars(ap.parse_args()))
