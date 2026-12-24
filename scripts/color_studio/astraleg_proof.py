"""Render matched clay comparisons in the same cameras as the working review."""
import cv2
from astraleg_audit import *
from astraleg_views import plates,samples,gallery
from setlist import label_for


def panels(a,side,layouts,px,extreme=False):
    poses=samples(a)
    if extreme:
        m,w,labels=bank(a,'pathTrialJ')
        for key in [*[f'test/holdout/{i}' for i in (624,626,633,636,849)],'secondary/capture/460']:
            idx=labels.index(key)
            poses[key]=m[idx],w[idx]
    out={}
    for name,items in layouts.items():
        columns=[]
        for title,slug,camera in items:
            key,ang,pitch=camera
            img=plates(a,side,[poses[slug]],[(key,ang,pitch)],px=px,geom=False)[0]
            columns.append((title,img))
        out[name]=columns
    return out


def compose(folder,who,side,name,src,dst):
    px=src[0][1].shape[0]
    margin=24
    gutter=8
    bar=84
    width=2*margin+bar+sum(k.shape[1] for _,k in src)+gutter*(len(src)-1)
    height=2*px+105+margin+gutter
    canvas=np.full((height,width,3),[27,23,21],np.uint8)
    face=cv2.FONT_HERSHEY_DUPLEX
    def text(s,x,y,color=(229,219,204),size=.56,thick=1):
        cv2.putText(canvas,s,(x,y),face,size,color,thick,cv2.LINE_AA)
    title={'contour':'Knee, calf and ankle','flexion':'Knee flexion',
           'support':'Heel and forefoot','oblique':'Oblique toe flexion','plantar':'Deep plantar flexion'}
    text(f'{label_for(who)}    /    {title[name]}    /    {side.lower()} leg',margin,39,
         (248,241,226),.74)
    cv2.line(canvas,(margin,60),(width-margin,60),(71,62,55),1)
    x=margin+bar
    for j,((title,before),(_,after)) in enumerate(zip(src,dst)):
        w=before.shape[1]
        size=min(.61,(w-12)/max(cv2.getTextSize(title,face,1.,1)[0][0],1))
        tw=cv2.getTextSize(title,face,size,1)[0][0]
        text(title,x+(w-tw)//2,89,(205,200,198),size)
        for i,(label,img) in enumerate((('Before',before),('After',after))):
            y=105+i*(px+gutter)
            if j==0:text(label,margin,y+25,(211,197,171)if i==0 else (122,221,244),.54)
            canvas[y:y+px,x:x+w]=img
        x+=w+gutter
    path=folder/f'{who}-{side}-{name}.png'
    assert cv2.imwrite(str(path),canvas,[cv2.IMWRITE_PNG_COMPRESSION,5])
    print(path.name,flush=True)


def layout(side,show):
    trailing='lunge59' if side=='Left' else 'switch59'
    layout={
        'contour':[
            ('Front','bind',('leg',0.,0.)),('Outer','bind',('leg',92.,0.)),
            ('Back','bind',('leg',180.,0.)),('Bent knee','squat55',('joint',56.,14.)),
            ('Heel','squat0',('ankle',147.,7.)),('Ankle under load','squat59',('ankle',98.,4.))],
        'flexion':[(s,k,('joint',a,14.))for s,k,a in [
            ('Start of squat','squat0',28.),('Descent','squat30',56.),
            ('Deep squat','squat55',56.),('Lateral view','squat55',100.)]],
        'support':[
            ('Standing','squat0',('planted',63.,19.)),
            ('Dorsiflexion','squat59',('planted',104.,7.)),
            ('Heel raised',trailing,('planted',-87.,5.)),
            ('Toe extension',trailing,('rays',-72.,7.))],
        'oblique':[(f'Holdout {i}',f'test/holdout/{i}',('foot',-84.,12.))for i in (624,626,633,636)],
        'plantar':[(f'{title}   /   {label}',key,('ankle',yaw,12.))
            for key,title in [('test/holdout/849','Holdout 849'),('secondary/capture/460','Capture 460')]
            for yaw,label in [(108.,'Side'),(164.,'Back')]]
    }
    return {k:v for k,v in layout.items()if k in show}


def run(opt):
    torch.set_num_threads(opt.threads)
    set_num_threads(opt.threads)
    if opt.proportion:
        from astraleg_compare import TARGET as sources
    else:sources=SOURCES
    out=BASE/opt.tag
    out.mkdir(exist_ok=True,parents=True)
    for who in ([opt.who]if opt.who else PAIR):
        a=ready(who,sources[who])
        for side in opt.sides:
            layouts=layout(side,opt.show)
            special='oblique'in layouts or 'plantar'in layouts
            pre=panels(a,side,layouts,opt.px,special)
            load(a,opt.tag,side)
            post=panels(a,side,layouts,opt.px,special)
            for k in layouts:compose(out,who,side,k,pre[k],post[k])
            if opt.extra:gallery(a,side,out,False,opt.extra)
        del a
        gc.collect()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--sides',choices=SIDES,nargs='+',default=['Left'])
    p.add_argument('--show',nargs='*',default=['contour','flexion','support'])
    p.add_argument('--extra',nargs='+')
    p.add_argument('--px',type=int,default=488)
    p.add_argument('--threads',type=int,default=3,choices=[1,2,3])
    p.add_argument('--proportion',action='store_true')
    run(p.parse_args())
