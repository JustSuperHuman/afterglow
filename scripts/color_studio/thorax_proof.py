"""Contact sheet of registered Cycles frames. No retouching."""
from print_proof import *
from pathlib import Path
import sys
def run(before,after,out,px=750,*choices):
    px=int(px)
    pad=26;gap=8
    h=round(px*840/1080)
    width=2*px+2*pad+gap
    shots=([tuple(map(int,s.split('/'))) for s in choices] if choices else [(0,60),(1,60),(7,60),(3,60)])
    img=Image.new('RGB',(width,183+len(shots)*(h+gap)+20),BG)
    d=ImageDraw.Draw(img)
    brand(img,pad,29,70,GOLD)
    words(d,pad+103,39,'MR COLOR     /     UPPER BODY',24,GOLD,'SemiBold')
    words(d,pad+101,88,'Chest and lats',50,LIGHT,'SemiBold')
    for j,(v,label) in enumerate([(before,'Previous preview'),(after,'Revised')]):
        x=pad+j*(px+gap)
        words(d,x+2,150,label,31,GOLD if j else MUTE,'Medium')
        for i,(a,f) in enumerate(shots):
            path=W/'studio'/v/str(a)/f'{f:04d}.png'
            frame=Image.open(path).convert('RGB')
            img.paste(frame.resize((px,h),Image.Resampling.LANCZOS),(x,183+i*(h+gap)))
    img.save(W/'review'/(out+'.png'))
if __name__=='__main__':run(*sys.argv[1:])
