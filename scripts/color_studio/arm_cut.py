"""Eight locked pairs. Six earlier/current shots and two current model studies."""
from rushes import *
from program import Chapter,curl,split,wide,press
from album import Track,FS
from dataclasses import replace
from pathlib import Path
import argparse,os
from thorax_cut import BG,badges,STUDIO
from setlist import programs
relax=replace(press,title='Relaxed return')
SHOTS=[(0,curl,'Mr Color · Front'), (1,wide,'Ms Color · Front'),
       (2,curl,'Mr Color · Elbow'), (3,wide,'Ms Color · Elbow'),
       (4,split,'Mr Color · Hands'), (5,split,'Ms Color · Hands'),
       (6,relax,'Front'), (7,relax,'Back')]
NAME='Mr and Ms Color - Arm movement'
def sound():
    song=Track('ms-color','demo')
    song.cut='arms'
    song.plan=[Chapter('rep',i*120,120,i,m,i%2,2) for i,(_,m,_) in enumerate(SHOTS)]
    song.bars=16
    song.size=32*FS
    song.buffer={k:v[:song.size]for k,v in song.buffer.items()}
    song.chords=[(38,57,60,65,69),(34,53,57,62,65),(41,57,60,65,69),(36,55,60,64,67)]
    song.note('cue','bell',72,30.87,.82,.122,-.11)
    song.note('cue','bell',79,31.046,.87,.116,.11)
    return song.render()
def stripe(label,d,y):
    d.rounded_rectangle((780,y-34,1038,y+34),radius=14,fill='#28384A')
    words(d,909,y+2,label,30,GOLD,'SemiBold','mm')
@lru_cache(8)
def plates(j):
    img=Image.new('RGB',(1080,1920),BG)
    d=ImageDraw.Draw(img)
    brand(img,40,20,72,GOLD)
    _,motion,view=SHOTS[j]
    together=j>=6
    name='MOTION STUDY' if together else ('MR COLOR' if j%2==0 else 'MS COLOR')
    header=('UNLOADED' if together else 'ARM MOVEMENT')
    main=('Upper-arm contact','Upper-arm contact','Elbow bend','Elbow bend','Hands on hips','Hands on hips',
          'Relaxed return','Relaxed return')[j]
    words(d,145,35,name+'     /     '+header,24,GOLD,'SemiBold')
    words(d,142,82,main,49,PAPER,'SemiBold')
    if together:
        stripe('MR COLOR',d,60)
        stripe('MS COLOR',d,1014)
    else:
        badges(d,60,False)
        badges(d,1014,True)
    angle=['Front view','Front view','Side view','Side view','Waist detail','Waist detail','Front view','Back view'][j]
    words(d,42,993,f'{j+1:02d} / 08      {angle.upper()}',24,GOLD,'SemiBold')
    words(d,39,1038,motion.title if not together else 'Arms at sides',45,PAPER,'SemiBold')
    return np.asarray(img)[:,:,::-1].copy()
def frame(src,dst,j,i,k):
    folder=src if (not k and j<6) else dst
    female=(k if j>=6 else j%2)
    return STUDIO/folder/('ms-color' if female else 'mr-color')/str(j)/f'{i:04d}.png'
def build(src,dst,j,i,proof=False):
    scene=plates(j).copy()
    for k in (0,1):
        file=frame(src,dst,j,i,k)
        a=cv2.imread(str(file),cv2.IMREAD_COLOR)
        if a is None:raise ValueError(str(file))
        if proof and a.shape!=(840,1080,3):a=cv2.resize(a,(1080,840),interpolation=cv2.INTER_LANCZOS4)
        assert a.shape==(840,1080,3),file
        y=120+k*951
        scene[y:y+840]=a
    for k in range(8):
        x=k*135
        scene[1911:,x:x+132]=(90,77,66)
        if k>j:continue
        length=132 if k<j else round((i+1)/120.*132)
        scene[1911:,x:x+length]=(64,208,255)
    return scene
def render(opt):
    if opt.proof:
        for j in range(8):
            i=60 if j in (2,3,5) else 0
            assert cv2.imwrite(str(W/'review'/('arm_sample'+str(j)+'.png')),build(opt.src,opt.dest,j,i,True))
        return
    for shot,_,_ in SHOTS:
        for k in (0,1):
            for i in range(120):
                file=frame(opt.src,opt.dest,shot,i,k)
                assert file.is_file() and file.stat().st_size>=8192,file
    track=sound()
    meta=track.with_suffix('.ffmeta')
    manifest=';FFMETADATA1\n'
    for j,(_,motion,view) in enumerate(SHOTS):
        manifest+=f'[CHAPTER]\nTIMEBASE=1/30\nSTART={j*120}\nEND={(j+1)*120}\ntitle={motion.title} | {view}\n'
    meta.write_text(manifest,encoding='utf8')
    out=W/'review'/'arms_edit.mp4'
    final=DEST/(NAME+'.mp4')
    cmd=['ffmpeg','-loglevel','error','-nostdin','-y','-f','rawvideo','-pixel_format','bgr24',
        '-video_size','1080x1920','-framerate','30','-i','-','-i',str(track),'-f','ffmetadata','-i',str(meta),
        '-map','0:v:0','-map','1:a:0','-map_chapters','2','-force_key_frames','0,4,8,12,16,20,24,28',
        '-vf','scale=out_color_matrix=bt709,format=yuv420p','-c:v','libx264','-preset','slow','-crf',str(opt.crf),
        '-threads','9','-g','120','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',
        '-c:a','aac','-b:a','192k','-ar','48000','-movflags','+faststart','-metadata','title='+NAME,
        '-metadata','artist=JustGains','-t','32',str(out)]
    job=subprocess.Popen(cmd,stdin=subprocess.PIPE,creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        for j,(c,m,v) in enumerate(SHOTS):
            print(j,m.title,v,flush=True)
            for i in range(120):
                a=build(opt.src,opt.dest,j,i)
                job.stdin.write(memoryview(a))
    finally:
        job.stdin.close()
        if job.wait():raise RuntimeError('Encoding error')
    os.replace(out,final)
    print(final,final.stat().st_size,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src');p.add_argument('dest')
    p.add_argument('--proof',action='store_true')
    p.add_argument('--crf',type=int,default=16)
    render(p.parse_args())

