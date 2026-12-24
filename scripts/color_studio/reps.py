"""Character-space input to movement films. Distances in metres, angles in degrees."""
from studio import *
from motion import helper_rotations
from scipy.ndimage import gaussian_filter1d as soften
from scipy.interpolate import CubicSpline

def sample(a,name):
    prefix=W/'sources'/a.who/name
    meta=json.loads(prefix.with_suffix('.json').read_text())
    assert a.joints==meta['joints']
    x=np.fromfile(prefix.with_suffix('.bin'),'<f4').reshape(meta['count'],-1,4,4).transpose(0,1,3,2).astype('d')
    s=meta['scale']
    p=x[:,len(a.jp):]
    m=x[:,:len(a.jp)]
    m[:,:,:3]/=s
    p[:,:,:3,3]/=s
    return m,p,meta

def info(a):
    for file in sorted((W/'sources'/a.who).glob('*.bin')):
        name=file.stem
        m,p,meta=sample(a,name)
        k=position(m,a.jp)
        q=a.analyze(m,'Left')
        y=k[:,a.idx['Hips'],1]
        yaw=-np.rad2deg(np.arctan2(m[:,a.idx['Spine2'],2,0],m[:,a.idx['Spine2'],0,0]))
        if 'raise'==name:key='upper-swing'
        elif name in ('squat','deadlift','lunge','twist'):key='knee'
        else:key='elbow'
        cols=(np.arange(0,len(q[key]),30))
        print(name,len(m),np.round(np.median(yaw),1),key,np.rint(q[key][cols]).astype(int),'hip',np.round([y.min(),y.max()],2),'feet', np.round(k[0,[a.idx['LeftFoot'],a.idx['RightFoot']]].flatten(),2))
        if name=='curl':print('pose',k[0,[a.idx[s]for s in ['Hips','Head','LeftArm','LeftForeArm','LeftHand']]],'props',p[0,:,:3,3],np.linalg.det(m[0,0,:3,:3]),'m.n',np.max(abs(m[0,:,:3,:3].transpose(0,2,1)@m[0,:,:3,:3]-np.eye(3))))
if __name__=='__main__':
    for who in sys.argv[1:] or PAIR:
        info(Model(who,weld=False))
