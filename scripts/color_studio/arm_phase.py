"""Match every decoded panel to its own frame and compare joint-motion phase."""
from pathlib import Path
import numpy as np
import cv2,subprocess
from arm_cut import frame
W=Path(__file__).resolve().parents[2]/'artifacts/color-refine'

def motion(cap,who,slug):
    d=np.load(W/'perform'/cap/who/(slug+'.npz'))
    p=d['mat'][:,:,:3,:3];n=d['names'].tolist()
    a,b=('Hips','LeftUpLeg') if slug=='lunge' else ('Hips','LeftArm') if slug=='release' else ('LeftArm','LeftForeArm')
    rel=p[:,n.index(a)].transpose(0,2,1)@p[:,n.index(b)]
    return np.degrees(np.arccos(np.clip((np.trace(rel@rel[0].T,axis1=1,axis2=2)-1)*.5,-1,1)))

def compare(movie,earlier,revised,before,after,unloaded):
    video=subprocess.Popen(['ffmpeg','-v','error','-xerror','-threads','5','-nostdin','-i',str(movie),'-map','0:v','-vf',
        'extractplanes=y','-f','rawvideo','-'],stdout=subprocess.PIPE,creationflags=subprocess.CREATE_NO_WINDOW)
    results=[]
    for j in range(8):
        slug='release' if j>=6 else 'lunge' if j>=4 else 'wide' if j%2 else 'curl'
        phase=[motion(unloaded if j>=6 else after if k else before,
                  'ms-color' if (k if j>=6 else j%2) else 'mr-color',slug) for k in (0,1)]
        corr=np.corrcoef(phase)[0,1]
        assert corr>.985 and max(abs(s[-1]-s[0]) for s in phase)<.15,(j,phase)
        errors=[]
        for i in range(120):
            pix=np.frombuffer(video.stdout.read(1080*1920),dtype=np.uint8).reshape(1920,1080)
            for k,y in enumerate((120,1071)):
                ref=cv2.imread(str(frame(earlier,revised,j,i,k)),cv2.IMREAD_COLOR)
                val=(cv2.resize(pix[y:y+840],(270,210),interpolation=cv2.INTER_AREA).astype('f')-16.)*(255./219.)
                # Use luminance so chroma resampling at fine edges cannot mask a timing error.
                def luma(a):
                    return cv2.transform(cv2.resize(a,(270,210),interpolation=cv2.INTER_AREA).astype('f'),np.array([[.0722,.7152,.2126]],np.float32))
                r=luma(ref);v=val
                errors.append([np.mean(abs(r-v)),np.std((r-v))/np.std(r)])
        peak=np.max(errors,0)
        print('phase correlation',j+1,round(corr,6),'peak indices',[s.argmax().item() for s in phase],'max panel error',peak.round(5),flush=True)
        assert peak[0]<2.3 and peak[1]<.06,(j,peak)
        results.append(dict(shot=j+1,phase=corr,peakFrames=[int(s.argmax())for s in phase],maxPanelLuma=float(peak[0]),maxRelativeError=float(peak[1])))
    assert not video.stdout.read(1) and video.wait()==0
    return results
