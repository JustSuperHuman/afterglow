"""Assemble native studio reels from synchronized, pre-multiplied renders."""
from movement import *
from PIL import Image,ImageDraw,ImageFont
import subprocess,cv2,time
from numba import njit
from functools import lru_cache

GOLD='#FFD040';INK='#131A23';MUTE='#A2ADBD';PAPER='#FAFBFC'
DEST=ROOT/'assets/characters/exports/Color studio'
DEST.mkdir(exist_ok=True,parents=True)
FONT=ROOT/'.cache/mocap/fonts'
LOGO=Image.open(W/'sources/logo.png').convert('RGBA')
cv2.setNumThreads(3)

@lru_cache(30)
def font(px,wt='Medium'):
    return ImageFont.truetype(str(FONT/('Poppins-'+wt+'.ttf')),px)

def words(draw,x,y,label,size=26,fill=INK,wt='Medium',anchor='lm'):
    draw.text((int(x),int(y)),label,anchor=anchor,font=font(size,wt),fill=fill)

def brand(pic,x,y,w,fill):
    stamp=LOGO.resize((w,round(w*LOGO.height/LOGO.width)),Image.Resampling.LANCZOS)
    pic.paste(fill,(x,y,x+stamp.width,y+stamp.height),stamp.getchannel('A'))

def writer(path,w=1920,h=1080,fps=30,quality=15):
    return subprocess.Popen(['ffmpeg','-loglevel','error','-nostdin','-y','-f','rawvideo','-pixel_format','bgr24',
        '-video_size',f'{w}x{h}','-framerate',str(fps),'-i','-','-an','-vf','scale=out_color_matrix=bt709,format=yuv420p',
        '-c:v','libx264','-crf',str(quality),'-preset','medium','-threads','7','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',
        '-movflags','+faststart',str(path)],stdin=subprocess.PIPE,creationflags=subprocess.CREATE_NO_WINDOW)

@lru_cache(4)
def backdrop(size,dark=False):
    y,x=np.indices((size,size),dtype='f')/(size-1)
    # Neutral infinite horizon with one feathered pool behind each figure.
    amount=np.exp(-((x-.49)**2/.19+(y-.443)**2/.28))
    ground=step((y-.695)/.33)
    accent=np.exp(-((x-.39)**2/.3+(y-.67)**2/.085))
    col=np.array([146,159,175] if not dark else [35,42,53],dtype='f')
    return np.clip(col+amount[...,None]*[57,54,45]+ground[...,None]*[35,33,28]+accent[...,None]*[9,8,6],0,255).astype('uint8')

def board(name,index,chapters):
    image=Image.new('RGB',(1920,1080),INK)
    draw=ImageDraw.Draw(image)
    brand(image,45,25,56,GOLD)
    words(draw,132,65,chapters[index]['title'],49,PAPER,'SemiBold')
    words(draw,954,64,name,32,'#E4EAF1','Medium','mm')
    for i in range(len(chapters)):
        x0=1480+68*i
        draw.rounded_rectangle((x0,60,x0+52,66),3,fill=GOLD if i<index else '#424B57')
    wall=Image.fromarray(backdrop(960))
    image.paste(wall,(0,120));image.paste(wall,(960,120))
    for i,label in enumerate(['BEFORE','AFTER']):
        x=i*960+34
        length=154 if i==0 else 135
        draw.rounded_rectangle((x,150,x+length,201),9,fill=GOLD if i else INK)
        words(draw,x+length/2,179,label,26,INK if i else PAPER,'SemiBold','mm')
    return np.array(image)[:,:,::-1].copy()

@njit(cache=True)
def composite(bg,fg):
    for y in range(len(fg)):
        for x in range(fg.shape[1]):
            a=255-int(fg[y,x,3])
            if a==255:continue
            for k in range(3):
                value=int(fg[y,x,k])+(int(bg[y,x,k])*a+127)//255
                bg[y,x,k]=min(value,255)

def contacts(panel,fg):
    size=fg.shape[0]
    # Detect a connected patch on each side of the floor. Avoid drawing shadows
    # under hands or onto a close crop.
    mask=fg[:,:,3]>164
    lower=size*73//100
    x=mask[lower:].any(0)
    ext=np.flatnonzero(x)
    if not len(ext):return
    # The bent thighs can join across the midline. Take the two separate
    # floor contacts below them even when the silhouette is continuous.
    for part in (ext[ext<size//2],ext[ext>=size//2]):
        if len(part)<8:continue
        a=part.min();b=part.max()+1
        y=lower+np.where(mask[lower:,a:b])[0].max()
        if y>size-8:continue
        fx=np.where(mask[y-14:y+1,a:b])[1]+a
        mid=(fx.min()+fx.max())*.5
        radius=12.+(fx.max()-fx.min())*.54
        x0=max(0,int(mid-4*radius));x1=min(size,int(mid+4*radius))
        y0=max(0,y-52);y1=min(size,y+52)
        dy,dx=np.ogrid[y0:y1,x0:x1]
        d=((dx-mid)/radius)**2+((dy-y+1)/7.)**2
        patch=panel[y0:y1,x0:x1]
        fade=(1.-.36*np.exp(-d)-.17*np.exp(-d*.135))[...,None]
        patch[:]=np.rint(patch*fade)

def frames(folder,tag,plan):
    size=plan['size']
    f=folder/(tag+'.bgra')
    count=plan['frames']
    if f.stat().st_size!=size*size*4*count:raise ValueError('Render incomplete '+str(f))
    return np.memmap(f,'uint8',mode='r',shape=(count,size,size,4))

@lru_cache(360)
def gauge(label,angle):
    img=Image.new('RGB',(349,103),INK)
    draw=ImageDraw.Draw(img)
    words(draw,179,55,label.upper(),25,MUTE,'Medium','rm')
    words(draw,329,52,f'{angle}°',45,GOLD,'SemiBold','rm')
    return np.asarray(img)[:,:,::-1].copy()

def build(who,out,preview=False):
    folder=W/'movement'/out/'bends'/who
    plan=json.loads((folder/'plan.json').read_text())
    chapters=plan['chapters']
    name='Mr Color' if who=='mr-color' else 'Ms Color'
    streams=[frames(folder,t,plan) for t in [plan['base'],plan['tag']]]
    a=Model(who,weld=False)
    _,m,_,_=timeline(a,'bends',chapters[0]['frames'])
    body=a.analyze(m,'Left')
    t0=time.perf_counter()
    export=DEST/f'{name} - Movement comparison.mp4'
    if not preview:pipe=writer(export)
    for j,clip in enumerate(chapters):
        board0=board(name,j,chapters)
        label='Elbow' if clip['kind'] in ('upper','press','arm') else 'Knee'
        if clip['kind']=='upper':read=a.analyze(m,'Right')['elbow']
        elif clip['kind']=='legs':read=a.analyze(m,'Right')['knee']
        else:read=body[label.lower()]
        n=clip['frames']
        for k in range(n):
            f=clip['start']+k
            save=k in [0,round(.51*(n-1))]
            if preview and not save:continue
            image=board0.copy()
            value=round(read[f])
            image[9:112,1095:1444]=gauge(label,value)
            dx=1480+68*j
            cv2.rectangle(image,(dx,60),(dx+round((k+1)/n*52),66),(64,208,255),-1)
            for i,stream in enumerate(streams):
                pic=cv2.resize(stream[f],(960,960),interpolation=cv2.INTER_AREA)
                panel=image[120:,960*i:960*(i+1)]
                if clip['kind'] in ('legs','full'):contacts(panel,pic)
                composite(panel,pic)
                length=154 if i==0 else 135
                for y in range(150,202):
                    dy=max(0.,abs(y-175.5)-16.5)
                    cut=round(9.-np.sqrt(max(0.,81.-dy*dy)))
                    sl=slice(i*960+34+cut,i*960+35+length-cut)
                    image[y,sl]=board0[y,sl]
            image[120:,959:961]=[35,26,19]
            if save:cv2.imwrite(str(folder/f'pair_{j}_{int(k>0)}.jpg'),image,[cv2.IMWRITE_JPEG_QUALITY,96])
            if not preview:pipe.stdin.write(image.tobytes())
        print('shot',j,'elapsed',round(time.perf_counter()-t0,1),flush=True)
    if not preview:
        pipe.stdin.close()
        if pipe.wait():raise RuntimeError('ffmpeg failed')
        print(export,export.stat().st_size)
if __name__=='__main__':
    for who in PAIR if sys.argv[1]=='pair' else (sys.argv[1],):build(who,sys.argv[2],'--preview' in sys.argv)
