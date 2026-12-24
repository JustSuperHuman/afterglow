"""Present exactly matched renders from the arm film in two columns."""
from arm_cut import *
def sheet(old,current,output,body=False):
    shots=[(0,0),(1,0),(0,32),(1,32)] if not body else [(2,32),(3,60),(4,60),(5,0)]
    px,h=1080,840
    gap=12;pad=40
    style='Elbows and hand placement' if body else 'Arm position at the sides'
    img=Image.new('RGB',(px*2+2*pad+gap,260+(h+gap)*len(shots)+30),BG)
    dr=ImageDraw.Draw(img)
    brand(img,pad,37,110,GOLD)
    words(dr,pad+153,56,'MR COLOR     /     MS COLOR',34,GOLD,'SemiBold')
    words(dr,pad+149,128,style,72,PAPER,'SemiBold')
    for k,title in enumerate(('Previous preview','Revised')):
        x=pad+k*(px+gap)
        words(dr,x+3,216,title,45,GOLD if k else '#C8D0E0','Medium')
        for r,(j,i) in enumerate(shots):
            photo=Image.open(frame(old,current,j,i,k)).convert('RGB')
            assert photo.size==(px,h)
            img.paste(photo,(x,260+(h+gap)*r))
    img.save(DEST/(output+'.png'))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('old');p.add_argument('current');p.add_argument('output');p.add_argument('--body',action='store_true')
    sheet(**vars(p.parse_args()))

