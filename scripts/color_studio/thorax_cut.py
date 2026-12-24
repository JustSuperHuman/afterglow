"""Synchronized studio comparison of the previous preview and the new rig."""
from rushes import *
from program import Chapter,curl,split,press,row
from album import Track,FS
import sys
import argparse
import os
from pathlib import Path

SHOTS=[(0,press,'Front'),(1,split,'Side'),(7,row,'Front'),(2,row,'Back'),(3,press,'Back'),(4,curl,'Front')]
BG='#111720'
MUTE='#BBC7D5'
NAME='Mr Color - Chest and lats'
STUDIO=W/'studio'
def sound():
    song=Track('mr-color','demo')
    song.cut='upper'
    song.plan=[Chapter('rep',i*120,120,i,m,r) for i,((_,m,_),r) in enumerate(zip(SHOTS,[0,1,0,1,0,1]))]
    song.bars=12
    song.size=24*FS
    song.buffer={k:v[:song.size]for k,v in song.buffer.items()}
    song.chords=[(38,57,60,65,69),(41,57,60,65,69),(34,53,57,62,65),
                 (36,55,60,64,67),(38,57,60,65,69),(38,53,57,60,65)]
    # The cadence lands on the return of the final curl.
    song.note('cue','bell',74,23.01,.963,.167,-.14)
    song.note('cue','bell',81,23.165,.792,.127,.14)
    return song.render()
def badges(d,top,after):
    bg=GOLD if after else '#344151'
    text='AFTER' if after else 'BEFORE'
    d.rounded_rectangle((829,top-34,1035,top+34),radius=14,fill=bg)
    words(d,932,top+2,text,32,BG if after else PAPER,'SemiBold','mm')
@lru_cache(8)
def plates(j):
    img=Image.new('RGB',(1080,1920),BG)
    d=ImageDraw.Draw(img)
    brand(img,40,19,72,GOLD)
    words(d,145,35,'MR COLOR     /     UPPER BODY',24,GOLD,'SemiBold')
    words(d,142,82,'Chest and lats',50,PAPER,'SemiBold')
    badges(d,60,False)
    _,motion,view=SHOTS[j]
    words(d,42,993,f'{j+1:02d} / 06      {view.upper()} VIEW',24,GOLD,'SemiBold')
    words(d,39,1038,motion.title,45,PAPER,'SemiBold')
    badges(d,1014,True)
    return np.asarray(img)[:,:,::-1].copy()
def frame(folder,shot,key):
    return STUDIO/folder/str(shot)/f'{key:04d}.png'
def build(src,dst,j,i,proof=False):
    scene=plates(j).copy()
    for idx,name in enumerate((src,dst)):
        file=frame(name,SHOTS[j][0],i)
        a=cv2.imread(str(file),cv2.IMREAD_COLOR)
        if a is None:raise ValueError(str(file))
        if proof:a=cv2.resize(a,(1080,840),interpolation=cv2.INTER_LANCZOS4)
        assert a.shape==(840,1080,3)
        y=120+idx*951
        scene[y:y+840]=a
    for k in range(6):
        x=k*180
        scene[1911:,x:x+177]=(90,77,66)
        if k>j:continue
        length=177 if k<j else round((i+1)/120.*177)
        scene[1911:,x:x+length]=(64,208,255)
    return scene
def render(opt):
    if opt.proof:
        for j in (0,1,2,4):
            cv2.imwrite(str(W/'review'/('upper_sample'+str(j)+'.png')),build(opt.src,opt.dest,j,60,True))
        return
    for shot,_,_ in SHOTS:
        for folder in [opt.src,opt.dest]:
            files=[frame(folder,shot,i)for i in range(120)]
            assert all(f.is_file() and f.stat().st_size>=8192 for f in files),(shot,folder)
    track=sound()
    meta=track.with_suffix('.ffmeta')
    manifest=';FFMETADATA1\n'
    for j,(_,motion,view) in enumerate(SHOTS):
        manifest+=f'[CHAPTER]\nTIMEBASE=1/30\nSTART={j*120}\nEND={(j+1)*120}\ntitle={motion.title} | {view}\n'
    meta.write_text(manifest,encoding='utf8')
    out=W/'review'/'torso_edit.mp4'
    final=DEST/(NAME+'.mp4')
    cmd=['ffmpeg','-loglevel','error','-nostdin','-y','-f','rawvideo','-pixel_format','bgr24',
        '-video_size','1080x1920','-framerate','30','-i','-','-i',str(track),'-f','ffmetadata','-i',str(meta),
        '-map','0:v:0','-map','1:a:0','-map_chapters','2','-force_key_frames','0,4,8,12,16,20',
        '-vf','scale=out_color_matrix=bt709,format=yuv420p','-c:v','libx264','-preset','slow','-crf',str(opt.crf),
        '-threads','9','-g','120','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',
        '-c:a','aac','-b:a','192k','-ar','48000','-movflags','+faststart','-metadata','title='+NAME,
        '-metadata','artist=JustGains','-t','24',str(out)]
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
    p.add_argument('src')
    p.add_argument('dest')
    p.add_argument('--proof',action='store_true')
    p.add_argument('--crf',type=int,default=16)
    render(p.parse_args())

