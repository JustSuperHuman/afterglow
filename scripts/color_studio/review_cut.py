"""Frame-accurate three-way edit with a common skeleton angle readout."""
from rushes import *
from review_plan import shots,order
import argparse
from functools import lru_cache

DARK=(15,20,27)
LEMON='#FFD236'
ICE='#F8FAFD'
ASH='#B7C1D0'
LABELS=['Original','Earlier pass','Revised']
WID,HEI,TOP,PANEL=1080,1920,143,562

@lru_cache(40)
def header(which):
    who,slug=order[which]
    shot=next(j for j in shots[who] if j.slug==slug)
    pic=Image.new('RGB',(WID,TOP),DARK);dr=ImageDraw.Draw(pic)
    brand(pic,38,31,65,LEMON)
    words(dr,134,45,'MR COLOR' if who.startswith('mr') else 'MS COLOR',26,LEMON,'SemiBold')
    words(dr,130,95,shot.title,51,ICE,'SemiBold')
    words(dr,WID-47,76,f'{which+1:02d} / {len(order):02d}',33,ASH,'Medium','rm')
    return np.asarray(pic)[:,:,::-1].copy()

@lru_cache(15)
def tag(i):
    name=LABELS[i]
    f=font(34,'SemiBold')
    w=round(f.getlength(name))+44
    pic=Image.new('RGBA',(w,67))
    d=ImageDraw.Draw(pic)
    d.rounded_rectangle((0,1,w-1,65),10,fill=LEMON if i==2 else (10,16,25,217))
    words(d,w/2,34,name,34,DARK if i==2 else ICE,'SemiBold','mm')
    return np.asarray(pic)

@lru_cache(360)
def footer(joint,degrees):
    pic=Image.new('RGB',(WID,HEI-TOP-3*PANEL),DARK);dr=ImageDraw.Draw(pic)
    words(dr,38,44,joint.upper()+' BEND',25,ASH,'SemiBold')
    words(dr,1019,47,str(degrees),44,LEMON,'SemiBold','rm')
    words(dr,1025,48,'°',42,LEMON,'SemiBold','lm')
    low=262;high=884;mid=45
    for j in range(6):
        x=low+(high-low)*j/5
        dr.line((x,mid-13,x,mid+13),fill='#637083',width=2)
    dr.rounded_rectangle((low,mid-3,high,mid+3),3,fill='#485466')
    current=low+min(1,degrees/150)*(high-low)
    dr.rounded_rectangle((low,mid-3,current,mid+3),3,fill=LEMON)
    dr.ellipse((current-10,mid-10,current+10,mid+10),fill=LEMON)
    return np.asarray(pic)[:,:,::-1].copy()

def edit(which,i,tags,folder,preview=False):
    who,slug=order[which]
    shot=next(j for j in shots[who] if j.slug==slug)
    pic=np.empty((HEI,WID,3),'uint8')
    pic[:TOP]=header(which)
    for b,model in enumerate(tags):
        y=TOP+PANEL*b
        file=W/'proof'/folder/model/who/slug/f'{i:04d}.png'
        frame=cv2.imread(str(file))
        if frame is None:raise FileNotFoundError(file)
        assert frame.shape==(PANEL,WID,3),frame.shape
        pic[y:y+PANEL]=frame
        pic[y:y+3]=[24,19,15]
        rgba=tag(b)
        h,w=rgba.shape[:2];alpha=rgba[:,:,3:]*.00392156863
        # Anchor the comparison labels in empty space throughout the rep.
        left=WID-w-32 if which in (0,5,6,7) else 32
        top=y+PANEL-h-24 if which in (2,3,5) else y+24
        target=pic[top:top+h,left:left+w]
        target[:]=np.rint(target*(1-alpha)+rgba[:,:,:3][:,:,::-1]*alpha)
    with np.load(W/'perform'/'src96'/who/(slug+'.npz')) as clip:
        deg=int(np.rint(clip['degrees'][i]))
    pic[TOP+3*PANEL:]=footer('Elbow' if shot.focus=='ForeArm' else 'Knee',deg)
    return pic

def main():
    p=argparse.ArgumentParser()
    p.add_argument('rev');p.add_argument('--folder',default='studio')
    p.add_argument('--preview',action='store_true')
    p.add_argument('--sculpt',action='store_true',help='Compare the unmodified rig, previous demo and current sculpt')
    p.add_argument('--index',type=int,default=0)
    p.add_argument('--frames',nargs='+',type=int,default=[48])
    p.add_argument('--output',default='Mr and Ms Color - Bend comparison.mp4')
    p.add_argument('--crf',type=int,default=16)
    args=p.parse_args()
    tags=['match_o','match_c',args.rev]
    if args.sculpt:
        tags[1]='approved'
        LABELS[:]=['Original','Prior demo','New sculpt']
        if args.output==p.get_default('output'):
            args.output='Mr and Ms Color - Joint sculpt.mp4'
    if args.preview:
        for t in args.frames:
            pic=edit(args.index,t,tags,args.folder,True)
            cv2.imwrite(str(W/'review'/f'board-{args.index:02d}-{t:02d}.png'),pic)
        return
    sink=writer(DEST/args.output,WID,HEI,30,args.crf)
    try:
        for j,(who,slug) in enumerate(order):
            print(j,who,slug,flush=True)
            for n in range(96):
                sink.stdin.write(edit(j,n,tags,args.folder).tobytes())
    finally:
        sink.stdin.close()
        if sink.wait():raise RuntimeError('Encode failed')
if __name__=='__main__':main()
