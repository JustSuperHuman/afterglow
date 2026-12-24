"""Matched before and after views, all shots four seconds apart."""
from rushes import *
from program import Chapter
from setlist import curl,split,wide,press,arnold,squat,row
from album import Track,FS
from dataclasses import replace
from pathlib import Path
import argparse,os
from thorax_cut import BG,badges,STUDIO

relax=replace(press,title='Relaxed return')
reach=replace(press,title='Cross-body reach')
SHOTS=[
    (relax,'Arms at sides','Front view','Shoulders and ribs'),
    (relax,'Arms at sides','Back view','Shoulders and upper back'),
    (curl,'Hammer curl','Side view','Biceps and elbow'),
    (wide,'Wide curl','Side view','Elbow and forearm'),
    (squat,'Front squat','Side view','Knee and thigh'),
    (split,'Split squat','Side view','Hip, knee and ankle'),
    (row,'Bent-over row','Back view','Shoulder blades and lats'),
    (arnold,'Arnold press','Front view','Chest and shoulders'),
    (reach,'Cross-body reach','Half speed','Arm and torso contact'),
    (reach,'Overhead sweep','Half speed','Shoulder and upper back'),
    (press,'Shoulder press','Turning view','Pectoral and lat folds'),
    (reach,'Crossover step','Half speed','Shins, ankles and feet'),
]
NAME='Mr and Ms Color - Contour comparison'
def sound():
    song=Track('mr-color','demo')
    song.cut='contours'
    song.plan=[Chapter('rep',i*120,120,i,m,i%2,2) for i,(m,*_) in enumerate(SHOTS)]
    song.bars=2*len(SHOTS)
    song.size=4*len(SHOTS)*FS
    song.buffer={k:np.zeros((song.size,2),v.dtype)for k,v in song.buffer.items()}
    song.chords=[(33,52,55,60,64),(36,52,55,59,62),(38,53,57,60,65),(41,57,60,64,67)]
    song.note('cue','bell',72,4*len(SHOTS)-1.05,.79,.099,-.11)
    song.note('cue','bell',79,4*len(SHOTS)-.875,.75,.115,.12)
    return song.render()

@lru_cache(len(SHOTS))
def plates(j):
    img=Image.new('RGB',(1080,1920),BG)
    d=ImageDraw.Draw(img)
    brand(img,40,22,73,GOLD)
    _,name,angle,detail=SHOTS[j]
    who='MS COLOR' if j%2 else 'MR COLOR'
    words(d,145,35,f'{who}     /     {j+1:02d} OF {len(SHOTS):02d}',24,GOLD,'SemiBold')
    words(d,142,82,name,47,PAPER,'SemiBold')
    badges(d,60,False)
    badges(d,1014,True)
    words(d,42,993,angle.upper(),24,GOLD,'SemiBold')
    words(d,39,1038,detail,44,PAPER,'SemiBold')
    return np.asarray(img)[:,:,::-1].copy()

def frame(src,dst,j,i,k):
    return STUDIO/(dst if k else src)/('ms-color' if j%2 else 'mr-color')/str(j)/f'{i:04d}.png'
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
    width=1080//len(SHOTS)
    for k in range(len(SHOTS)):
        x=k*width
        scene[1911:,x:x+width-3]=(90,77,66)
        if k>j:continue
        length=width-3 if k<j else round((i+1)/120.*(width-3))
        scene[1911:,x:x+length]=(64,208,255)
    return scene
def render(opt):
    if opt.proof:
        for j in range(len(SHOTS)):
            i=0 if j in (0,1) else 60
            assert cv2.imwrite(str(W/'review'/('contour_sample'+str(j)+'.png')),build(opt.src,opt.dest,j,i,True))
        return
    for shot in range(len(SHOTS)):
        for k in (0,1):
            for i in range(120):
                file=frame(opt.src,opt.dest,shot,i,k)
                assert file.is_file() and file.stat().st_size>=8192,file
    track=sound()
    meta=track.with_suffix('.ffmeta')
    manifest=';FFMETADATA1\n'
    for j,(_,title,view,detail) in enumerate(SHOTS):
        who='Ms Color' if j%2 else 'Mr Color'
        manifest+=f'[CHAPTER]\nTIMEBASE=1/30\nSTART={j*120}\nEND={(j+1)*120}\ntitle={who} | {title} | {view}\n'
    meta.write_text(manifest,encoding='utf8')
    out=W/'review'/'contours_edit.mp4'
    final=DEST/(NAME+'.mp4')
    cmd=['ffmpeg','-loglevel','error','-nostdin','-y','-f','rawvideo','-pixel_format','bgr24',
        '-video_size','1080x1920','-framerate','30','-i','-','-i',str(track),'-f','ffmetadata','-i',str(meta),
        '-map','0:v:0','-map','1:a:0','-map_chapters','2','-force_key_frames',','.join(str(4*j)for j in range(len(SHOTS))),
        '-vf','scale=out_color_matrix=bt709,format=yuv420p','-c:v','libx264','-preset','slow','-crf',str(opt.crf),
        '-threads','9','-g','120','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',
        '-c:a','aac','-b:a','192k','-ar','48000','-movflags','+faststart','-metadata','title='+NAME,
        '-metadata','artist=JustGains','-t',str(4*len(SHOTS)),str(out)]
    job=subprocess.Popen(cmd,stdin=subprocess.PIPE,creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        for j,(m,title,v,detail) in enumerate(SHOTS):
            print(j,title,v,flush=True)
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
