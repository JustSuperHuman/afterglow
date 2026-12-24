"""Vertical workouts edited to the original 120 BPM score. Every phase is timed from the rig."""
from rushes import *
from program import *
from pathlib import Path
from functools import lru_cache
from PIL import ImageFont
from dataclasses import replace
import argparse,os

WIDTH,HEIGHT=1080,1920
LEMON='#FFD238';ICE='#FCFDFF';STONE='#D7DEE6'
BLACK=(11,15,23);BASE=tuple(reversed(BLACK))
BGRA=(17,24,33,177)
PROOF=W/'review'
GOLD_BGR=(56,210,255)

def clock(secs):return '%d:%02d'%(secs//60,secs%60)
def ink(d,x,y,label,px,fill=ICE,wt='SemiBold',anchor='lm',maxwidth=1100):
    while font(px,wt).getlength(label)>maxwidth:px-=1
    words(d,x,y,label,px,fill,wt,anchor)

def blank(h):
    plate=Image.new('RGBA',(WIDTH,h))
    return plate,ImageDraw.Draw(plate)

def strip(img):
    a=np.asarray(img)
    color=a[:,:,:3][:,:,::-1].astype('uint16')
    mask=a[:,:,3:4].astype('uint16')
    return ((color*mask+127)//255).astype('uint8'),np.repeat((255-mask).astype('uint8'),3,axis=2)
def place(data,offset,layers):
    ink,mask=layers
    dst=data[offset:offset+len(ink)]
    cv2.multiply(dst,mask,dst,scale=1./255)
    cv2.add(dst,ink,dst=dst)

@lru_cache(12)
def shade(h,top,depth,style):
    x=np.linspace(1.,0.,h,dtype='f')
    a=np.power(np.sin(np.pi*.5*(x if top else x[::-1])),1.72)*depth
    tint=(15,20,27) if not style else (23,19,17)
    m=np.empty((h,WIDTH,4),'uint8')
    m[:,:,:3]=tint
    m[:,:,3]=np.rint(a[:,None]*255.)
    return strip(Image.fromarray(m))

@lru_cache(72)
def title(who,idx,label,hand,action):
    image,d=blank(215)
    brand(image,50,73,66,LEMON)
    who_txt=label_for(who).upper()
    sub=who_txt+('   /   '+hand.upper() if hand else '')
    ink(d,147,83,sub,26,LEMON,'SemiBold',maxwidth=685)
    ink(d,143,148,label,64,ICE,'SemiBold',maxwidth=730)
    if action:
        ink(d,1027,124,f'{idx+1:02d} / 05',35,ICE,'Medium','rm')
    return strip(image)

@lru_cache(280)
def base_caption(top,second,seconds,is_demo):
    img,d=blank(195)
    ink(d,53,42,top,28,LEMON,'SemiBold',maxwidth=743)
    ink(d,51,105,second,54,ICE,'SemiBold',maxwidth=721)
    if not is_demo:
        ink(d,1026,87,clock(seconds),68,ICE,'Medium','rm')
    return strip(img)

@lru_cache(94)
def prep_caption(hint,label,seconds,done=False):
    img,d=blank(375)
    ink(d,55,116,hint,32,LEMON,'SemiBold',maxwidth=720)
    ink(d,51,202,label,72,ICE,'SemiBold',maxwidth=738 if not done else 978)
    if not done:
        ink(d,928,155,str(seconds),80,ICE,'Medium','mm')
    return strip(img)

def progress_bar(pic,i,ratio):
    x0=53;x1=1027;gap=12
    w=(x1-x0-gap*4)/5
    for n in range(5):
        x=round(x0+n*(w+gap));end=round(x0+n*(w+gap)+w)
        cv2.line(pic,(x,31),(end,31),(98,98,99),5,cv2.LINE_AA)
        until=1. if n<i else ratio if n==i else 0.
        if until>.0001:cv2.line(pic,(x,31),(round(x+(end-x)*until),31),GOLD_BGR,5,cv2.LINE_AA)

def line(pic,x,y,span,q):
    cv2.line(pic,(x,y),(x+span,y),(103,102,103),5,cv2.LINE_AA)
    end=round(span*np.clip(q,0,1))
    cv2.line(pic,(x,y),(x+end,y),GOLD_BGR,5,cv2.LINE_AA)
    cv2.circle(pic,(x+end,y),8,GOLD_BGR,-1,cv2.LINE_AA)

def design(pic,who,chapter,i):
    c=chapter
    warm=who=='mr-color'
    demo=c.passes==2
    action=c.kind=='rep'
    place(pic,0,shade(303,True,.91,warm))
    if action:
        pivot=TURN[c.move.slug]
        first=i<pivot
        cue=c.move.cues[0 if first else 1]
        seconds=((c.passes-c.rep)*REP-i+29)//30
        top=f'REP  {c.rep+1} / {c.passes}'
        place(pic,HEIGHT-279,shade(279,False,.926,warm))
        place(pic,0,title(who,c.index,c.move.title,c.lower,True))
        place(pic,HEIGHT-195,base_caption(top,cue,0 if demo else seconds,demo))
        phase= i/(pivot-1) if first else (i-pivot)/(REP-1-pivot)
        if demo:
            # A moving beat dot makes both halves of the rep legible without a timer.
            cx=974;cy=HEIGHT-111
            cv2.circle(pic,(cx,cy),49,(113,109,104),7,cv2.LINE_AA)
            cv2.ellipse(pic,(cx,cy),(49,49),-90.,0.,360.*(i+1)/REP,GOLD_BGR,7,cv2.LINE_AA)
            s=-1 if c.move.slug in ('squat','lunge') else 1
            if not first:s*=-1
            off=round(4*np.sin(phase*np.pi))*s
            v=np.array([[cx-15,cy+off+s*3],[cx,cy+off-13*s],[cx+15,cy+off+s*3]],np.int32)
            cv2.polylines(pic,[v],False,(252,252,255),4,cv2.LINE_AA)
            cv2.line(pic,(cx,cy+off-11*s),(cx,cy+off+16*s),(252,252,255),4,cv2.LINE_AA)
        line(pic,56,HEIGHT-37,968,(i+1)/REP)
        progress_bar(pic,c.index,(c.rep+(i+1)/REP)/c.passes)
    else:
        done=c.kind=='finish'
        secs=(c.frames-i+29)//30
        if done:
            text='Full body';line1='5 MOVES   /   40 REPS';line2='Workout complete';style='TRAINING'
        elif c.kind=='change':
            text='Switch sides';line1='LEFT LEG FORWARD';line2=c.move.title;style='4 REPS LEFT'
        else:
            text='Full body' if not c.index else 'Rest'
            style='5 MOVES   /   8 REPS EACH' if c.index==0 else 'NEXT SET'
            line1=('START WITH' if not c.index else 'UP NEXT')+'   /   '+c.lower.upper()
            line2=c.move.title
        place(pic,0,title(who,c.index,text,style,False))
        place(pic,HEIGHT-551,shade(551,False,.963,warm))
        if not done:
            pt=(928,HEIGHT-220)
            cv2.circle(pic,pt,88,(131,124,115),8,cv2.LINE_AA)
            cv2.ellipse(pic,pt,(88,88),-90.,0.,360*(1.-i/c.frames),GOLD_BGR,8,cv2.LINE_AA)
        place(pic,HEIGHT-375,prep_caption(line1,line2,secs,done))
        progress_bar(pic,c.index,1. if done else .5 if c.kind=='change' else 0.)
    return pic

def path(root,who,c,i):
    cam,frame=c.take(i)
    return W/'studio'/root/who/(str(1+c.index)+'-'+c.move.slug)/str(1+cam)/f'{frame:04d}.png'

def stills(args):
    who=args.who
    plan=program(who,args.cut)
    for idx,chapter in enumerate(plan):
        if args.indices and idx not in args.indices:continue
        i=0 if chapter.kind=='finish' else min(chapter.frames-1,args.frame)
        shot=path(args.folder,who,chapter,i)
        pic=cv2.imread(str(shot))
        if pic is None:continue
        if pic.shape[:2]!=(HEIGHT,WIDTH):pic=cv2.resize(pic,(WIDTH,HEIGHT),interpolation=cv2.INTER_CUBIC)
        v=design(pic,who,chapter,i)
        name=f'edit-{args.folder}-{who[:2]}-{args.cut}-{idx:02d}.png'
        cv2.imwrite(str(PROOF/name),v)
        print(name,flush=True)

def assemble(args):
    who=args.who
    chapters=program(who,args.cut)
    duration=chapters[-1].end/FPS
    name=label_for(who)+' - '+('Movement preview' if args.cut=='demo' else 'Full body workout')
    name+=args.suffix
    final=DEST/(name+'.mp4')
    out=PROOF/(name+' - encoding.mp4')
    sound=W/'audio'/(who+'-'+args.cut+'.wav')
    assert sound.is_file()
    # Validate the stage before starting a lengthy encode.
    for c in chapters:
        for i in range(c.frames):
            file=path(args.folder,who,c,i)
            if not file.is_file() or file.stat().st_size<8192:raise FileNotFoundError(file)
    metadata=W/'audio'/(who+'-'+args.cut+'-chapters.txt')
    cues=list(markers(who,args.cut))
    contents=';FFMETADATA1\n'
    for start,end,heading in cues:
        contents+=f'[CHAPTER]\nTIMEBASE=1/30\nSTART={start}\nEND={end}\ntitle={heading}\n'
    metadata.write_text(contents,encoding='utf8')
    force=','.join(str(start/30) for start,end,heading in cues)
    args_ff=['ffmpeg','-nostdin','-loglevel','error','-y','-f','rawvideo','-pixel_format','bgr24',
        '-video_size','1080x1920','-framerate','30','-i','-','-i',str(sound),'-f','ffmetadata','-i',str(metadata),
        '-map','0:v','-map','1:a','-map_chapters','2','-force_key_frames',force,
        '-vf','scale=out_color_matrix=bt709,format=yuv420p','-c:v','libx264','-preset','medium',
        '-crf',str(args.crf),'-threads','9','-g','120','-pix_fmt','yuv420p',
        '-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',
        '-c:a','aac','-b:a','192k','-ar','48000','-movflags','+faststart',
        '-metadata','title='+name,'-metadata','artist=JustGains','-t',str(duration),str(out)]
    process=subprocess.Popen(args_ff,stdin=subprocess.PIPE,creationflags=subprocess.CREATE_NO_WINDOW)
    begin=time.time()
    try:
        for c in chapters:
            print(c.start,c.kind,c.move.slug,c.rep+1,c.lead,round(time.time()-begin,1),flush=True)
            for i in range(c.frames):
                frame=cv2.imread(str(path(args.folder,who,c,i)),cv2.IMREAD_COLOR)
                if frame is None or frame.shape!=(HEIGHT,WIDTH,3):raise ValueError(str(path(args.folder,who,c,i)))
                frame=design(frame,who,c,i)
                process.stdin.write(memoryview(frame))
    finally:
        process.stdin.close()
        if process.wait():raise RuntimeError('Movie encoding failed')
    os.replace(out,final)
    print(final,final.stat().st_size,flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('who',choices=PAIR)
    cli.add_argument('cut',choices=['demo','session'])
    cli.add_argument('--folder',default='film')
    cli.add_argument('--suffix',default='')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--indices',nargs='+',type=int)
    cli.add_argument('--frame',type=int,default=60)
    cli.add_argument('--crf',type=int,default=16)
    args=cli.parse_args()
    if args.preview:stills(args)
    else:assemble(args)
