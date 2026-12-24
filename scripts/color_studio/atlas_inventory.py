"""Report allocation and make contact sheets of embedded materials for visual inspection."""
import numpy as np
import cv2, sys
from studio import W,Model,PAIR
def load(g,i):
    source=g.gltf['textures'][i]['source']
    return cv2.imdecode(np.frombuffer(g.view_bytes(g.gltf["images"][source]["bufferView"]),np.uint8),-1)
def run(who,tag):
    model=Model(who,tag,weld=False);gl=model.g.gltf
    print(who,'maps',len(gl['images']))
    sheet=[]
    for i,texture in enumerate(gl['textures']):
        ix=texture['source'];info=gl['images'][ix]
        img=load(model.g,i)
        print(i,ix,info.get('name','texture')[:28],info['mimeType'][6:],img.shape,round(gl['bufferViews'][info['bufferView']]['byteLength']/1048576,2),np.round(img[::32,::32].reshape(-1,img.shape[2]).mean(0)).astype(int))
        s=208
        sample=cv2.resize(img,(s,s),interpolation=cv2.INTER_AREA)
        if sample.shape[-1]==4:
            opacity=sample[:,:,3:].astype('f')/255.
            sample=(opacity*sample[:,:,:3]+(1.-opacity)*62).astype('uint8')
        cv2.putText(sample,f'{i} / {ix}',(3,19),cv2.FONT_HERSHEY_SIMPLEX,.56,(15,15,15),3,cv2.LINE_AA)
        cv2.putText(sample,f'{i} / {ix}',(3,19),cv2.FONT_HERSHEY_SIMPLEX,.56,(85,216,255),1,cv2.LINE_AA)
        sheet.append(sample)
    while len(sheet)%5:sheet.append(np.zeros_like(sample))
    cv2.imwrite(str(W/'review'/f'{who}-{tag}-sheets.jpg'),np.vstack([np.hstack(sheet[i:i+5])for i in range(0,len(sheet),5)]),[cv2.IMWRITE_JPEG_QUALITY,95])
if __name__=='__main__':
    for who in PAIR:run(who,sys.argv[1])
