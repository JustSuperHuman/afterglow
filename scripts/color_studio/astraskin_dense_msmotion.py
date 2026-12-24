"""Verify temporal smoothness and paired profile views for the Ms Color neck adjustment."""
from astraskin_dense_mscheck import *
from astraskin_dense_mslimit import release
from astraskin_dense_join import material_primitive,attachment_normal
from astraskin_dense_neck import body
from studio import quat
from scipy.spatial.transform import Rotation
import argparse

def temporal(a,r,z):
    # Maxima below count only consecutive source rows within each clip, excluding
    # clip-to-clip cuts. Check loops separately via the source clock's adjacency.
    touched=z[:,7]>1.e-9
    before=r.adjacent()
    sel=np.flatnonzero(touched|touched[before])
    old=r.matrices(sel);new=apply(a,old)
    former=r.matrices(before[sel]);updated=apply(a,former)
    H,N=a.idx['Head'],a.idx['Neck']
    def change(head,prev):
        left=relative(head,H,N)
        right=relative(prev,H,N)
        return np.degrees(Rotation.from_matrix(left@right.swapaxes(1,2)).magnitude())
    def stats(arr):
        i=np.argmax(arr)
        return dict(mean=float(np.mean(arr)),peak=float(arr[i]),peakRow=int(sel[i]))
    src=change(old,former);out=change(new,updated)
    theta=np.abs(z[sel,0]-z[before[sel],0]);tilt=np.abs(z[sel,1]-z[before[sel],1])
    result=dict(measuredSteps=len(sel),innerLoops=len(np.intersect1d(sel,r.steps[:-1])),
                sourceRelativeDegrees=stats(src),outputRelativeDegrees=stats(out),
                sourcePitchDegrees=stats(theta),outputPitchDegrees=stats(tilt),
                correctionPitchDegrees=stats(np.abs(z[sel,7]-z[before[sel],7])),
                relativeMaxIncrease=float((out-src).max()),pitchMaxIncrease=float((tilt-theta).max()))
    # The affected roll is C2-continuous at onset and strictly increasing,
    # tested on a dense angular grid independent of sampled exercise speed.
    pitch=np.linspace(-65.,110.,175001)
    mapped=pitch-release(pitch)
    deriv=np.diff(mapped)/np.diff(pitch)
    result['minDerivative']=float(deriv.min());result['maxDerivative']=float(deriv.max())
    result['examples']={str(i):dict(source=r.name(i),inDegrees=float(z[i,0]),outDegrees=float(z[i,1]))
                       for i in (15597,15598,15601,15606,60406,60860,61589,62110,62789)}
    print('step',result,flush=True)
    return result

def plates(a,r,tag,batch,rows):
    k=head(a)
    ids,f,slot=body(a)
    hfaces=k.f+len(ids)
    allfaces=np.concatenate([f,hfaces])
    strip=f[(abs(a.p[ids[f],0])<.13).all(1)]
    near=np.concatenate([strip,hfaces])
    material=material_primitive(a,7)
    hnormal=a.g.accessor(material['attributes']['NORMAL'])
    active=Skin(a,ids,device='cpu',normals=True)
    frame=r.matrices(rows)
    W=complete_weights(a,frame,r.coefs(rows),r.spec['shapes'])
    m=a.canonical(np.concatenate([frame,apply(a,frame)]),'Spine2')
    body_q,body_n=map(to_np,active.evaluate(m,np.concatenate([W,W])))
    extra_q=k.evaluate(m)
    extra_n=attachment_normal(a,k,m,hnormal)
    data=np.concatenate([body_q,extra_q],1)
    norms=np.concatenate([body_n,extra_n],1)
    # Identical cameras/pivots across each pair. Strip outer arm geometry for
    # the small rear and side views to show head-to-neck contact unobscured.
    groups=[]
    for j,row in enumerate(rows):
        poses=[]
        headpoint=position(m[j,a.idx['Head']],a.jp[a.idx['Head']])
        neckpoint=position(m[j,a.idx['Neck']],a.jp[a.idx['Neck']])
        center=.84*headpoint+.16*neckpoint
        nape=position(m[j,a.idx['Neck']],np.array([0.,1.537,-.012]))
        nape=.5*nape+.5*position(m[j,a.idx['Head']],np.array([0.,1.615,-.015]))
        for mode,index in [('Source',j),('Limited',len(rows)+j)]:
            parts=[]
            pitch=float(backward(relative(m[index],a.idx['Head'],a.idx['Neck'])))
            for view,(yaw,yoff,mid,width,faces)in enumerate([(91.,.03,center,.514,allfaces),
                                                          (98.,-.01,nape,.172,near),
                                                          (-132.,-.02,nape,.202,near)]):
                t=np.deg2rad(yaw)
                axis=np.array([np.sin(t),yoff,np.cos(t)])
                shot=render(data[index],norms[index],faces,np.zeros(len(faces)),mid,axis,np.array([0.,1.,0.]),width,302,1)
                label=f'{int(row)}   {mode}   {pitch:.1f} deg' if not view else ''
                if label:cv2.putText(shot,label,(7,21),cv2.FONT_HERSHEY_DUPLEX,.45,(110,194,244),1,cv2.LINE_AA)
                parts.append(shot)
            poses.append(np.hstack(parts))
        groups.append(np.hstack([np.hstack([poses[0][:,v*302:(v+1)*302],poses[1][:,v*302:(v+1)*302]])for v in range(3)]))
    path=OUT/(tag+'-nape-'+batch+'-'+str(rows[0])+'.jpg')
    assert cv2.imwrite(str(path),np.vstack(groups),[cv2.IMWRITE_JPEG_QUALITY,95])
    print(path,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='studio47')
    p.add_argument('--batch',default='trial1')
    p.add_argument('--no-plates',action='store_true')
    opt=p.parse_args()
    a,k,r=ready_ms(opt.tag)
    z=np.load(OUT/(opt.tag+'-nape-'+opt.batch+'-clock.npz'))['summary']
    save_summary(opt.tag+'-nape-'+opt.batch+'-speed',temporal(a,r,z))
    if not opt.no_plates:
        for rows in [np.array([15598,15601,15604]),np.array([60406,60860,61589]),np.array([62110,62789,53190])]:
            plates(a,r,opt.tag,opt.batch,rows)
