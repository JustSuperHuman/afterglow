"""Decode the entire deliverable and verify duration, track layout and camera motion."""
from pathlib import Path
import cv2,numpy as np
import subprocess,json,sys,os
from program import program,markers
ROOT=Path(__file__).resolve().parents[2]
W=ROOT/'artifacts/color-refine'
DEST=ROOT/'assets/characters/exports/Color studio'
cv2.setNumThreads(2)
def check(movie,mode,who,*source):
    name=movie.stem
    meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-print_format','json','-show_format','-show_streams','-show_chapters',str(movie)]))
    vid=next(i for i in meta['streams'] if i['codec_type']=='video')
    sound=[i for i in meta['streams'] if i['codec_type']=='audio']
    assert vid['codec_name']=='h264' and vid['pix_fmt']=='yuv420p'
    assert int(vid['height'])*9==int(vid['width'])*16
    assert vid['avg_frame_rate']=='30/1'
    if mode in ('upper','arms'):
        if mode=='arms':from arm_cut import SHOTS
        else:from thorax_cut import SHOTS
        n=120*len(SHOTS)
        assert (vid['width'],vid['height'])==(1080,1920)
        assert len(sound)==1 and sound[0]['codec_name']=='aac'
        assert abs(float(sound[0]['duration'])-n/30)<.04
        assert int(sound[0]['channels'])==2 and int(sound[0]['sample_rate'])==48000
        cuts=list(range(0,n+1,120))
        assert len(meta['chapters'])==len(SHOTS)
        for j,((_,motion,view),actual) in enumerate(zip(SHOTS,meta['chapters'])):
            assert abs(float(actual['start_time'])-4*j)<.005
            assert abs(float(actual['end_time'])-4*(j+1))<.005
            assert actual['tags']['title']==motion.title+' | '+view
        paired=[]
    elif mode=='proof':
        assert not sound
        n=768
        cuts=list(range(0,n+1,96))
    else:
        assert sound and sound[0]['codec_name']=='aac'
        chapters=program(who,mode)
        n=chapters[-1].end
        expected=list(markers(who,mode))
        assert len(meta['chapters'])==len(expected)
        for spec,actual in zip(expected,meta['chapters']):
            first,last,title=spec
            assert actual['tags']['title']==title and abs(float(actual['start_time'])-first/30)<.01
            assert abs(float(actual['end_time'])-last/30)<.04
        cuts=[i.start for i in chapters]+[n]
        assert abs(float(sound[0]['duration'])-n/30)<.04
    assert int(vid['nb_frames'])==n and abs(float(vid['duration'])-n/30)<.001
    proc=subprocess.Popen(['ffmpeg','-y','-v','error','-xerror','-threads','5','-nostdin','-i',str(movie),'-map','0:v','-vf',
        'scale=288:512:flags=area,format=gray','-f','rawvideo','-','-map','0:a?','-f','null',os.devnull] if sound else
        ['ffmpeg','-v','error','-xerror','-threads','5','-nostdin','-i',str(movie),'-vf','scale=288:512:flags=area,format=gray','-f','rawvideo','-'],stdout=subprocess.PIPE,creationflags=subprocess.CREATE_NO_WINDOW)
    steps=[];texture=[]
    for i in range(n):
        data=proc.stdout.read(288*512)
        if len(data)!=288*512:raise RuntimeError('short decode at frame '+str(i))
        v=np.frombuffer(data,np.uint8).reshape(512,288)[61:-60].copy()
        if mode in ('upper','arms'):
            pair=np.frombuffer(data,np.uint8).reshape(512,288)
            panels=np.stack((pair[35:254,6:-6],pair[288:507,6:-6])).copy()
            if i%120==0:paired.append([])
            else:paired[-1].append(np.abs(panels.astype('f')-previous).mean((1,2)))
            previous=panels
        steps.append(0. if not i else float(cv2.absdiff(last,v).mean()))
        texture.append(float(v.std()))
        last=v
    assert not proc.stdout.read(1) and proc.wait()==0
    if mode in ('upper','arms'):
        for j,shot in enumerate(paired):
            signal=np.asarray(shot)
            c=np.corrcoef(signal.T)[0,1]
            print('shot',j+1,'motion',signal.mean(0).round(3),'sync',round(c,4))
            assert signal.mean(0).min()>.08,(j,c)
            if mode!='arms' or not source:assert c>.85,(j,c)
    stats=[]
    for i,j in zip(cuts[:-1],cuts[1:]):
        s=steps[i+1:j]
        energy=sum(s)/(j-i)
        stats.append(dict(first=i,frames=j-i,mean=round(energy,4),peak=round(max(s),3),frame=i+1+int(np.argmax(s))))
        if mode=='proof' or mode=='demo' or j<n:assert energy>.065,(i,j,energy)
    assert min(texture)>8.
    data=dict(movie=movie.name,bytes=movie.stat().st_size,frames=n,seconds=n/30,width=vid['width'],height=vid['height'],
              audio=bool(sound),min_contrast=min(texture),chapters=stats)
    if mode=='arms' and source:
        from arm_phase import compare
        data['alignment']=compare(movie,*source)
    (W/'metrics'/(name+'.json')).write_text(json.dumps(data,indent=2))
    print(movie.name,n,'frames',round(n/30,2),'s',vid['width'],vid['height'],'bytes',movie.stat().st_size,'minimum contrast',round(min(texture),2),'shot mean motion',[i['mean']for i in stats[:8]],flush=True)
if __name__=='__main__':
    mode,who,file,*source=sys.argv[1:]
    check(DEST/file,mode,who,*source)
