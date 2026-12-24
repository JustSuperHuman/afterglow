"""Install optional, asset-specific motion controls in a new model pair."""
from studio import W,PAIR,Model
import json,argparse

def configure_grip(a,tag):
    if tag:
        calibration=json.loads((W/'work'/tag/f'{a.who}-travel.json').read_text())
        if not all(s+'Pad' in a.profile for s in ('Left','Right')):
            pads=json.loads((W/'work'/'pads1'/(a.who+'-pads.json')).read_text())
            for s in ('Left','Right'):a.profile.setdefault(s+'Pad',pads[s+'Pad'])
        a.profile.update(calibration)

def update(a,opt):
    if opt.pads:
        pads=json.loads((W/'work'/opt.pads/(a.who+'-pads.json')).read_text())
        a.profile.update(pads)
    configure_grip(a,getattr(opt,'fingers',None))
    if getattr(opt,'nape',False) and a.who=='ms-color':
        a.profile['NeckExtension']=[[46.,6.,32.]]
    if opt.shoulder:
        body=json.loads((W/'work'/opt.shoulder/f'{a.who}-envelope.json').read_text())
        assert len(opt.tuning)==8
        anchors=[]
        for side,sign in [('Left',1.),('Right',-1.)]:
            p=a.head(side+'Shoulder')
            length=float(((a.head(side+'Arm')-a.head(side+'ForeArm'))**2).sum()**.5)
            anchors.append([sign*p[0]*1000.,(p[1]-a.hh)*1000.,p[2]*1000.,length*1000.])
        a.profile.update(ShoulderAnchors=anchors,ShoulderField=body['rows'],ShoulderDetail=body['network'],
                         ShoulderSettings=[[body['smooth'],body['bound'],*opt.tuning]])
    if getattr(opt,'girdle',None) or getattr(opt,'corridor',None):
        from girdle import set_profile
        set_profile(a,opt.girdle,corridor=getattr(opt,'corridor',None),carry=getattr(opt,'carry',None))
    if opt.motion:
        net=json.loads((W/'work'/opt.motion/f'{a.who}-swivel.json').read_text())
        length=float(((a.head('LeftUpLeg')-a.head('LeftLeg'))**2).sum()**.5)
        wrist=[78.,74.,32.,43.,.162,.78]
        a.profile.update(MotionFit=[[net['bound'],length*1000.],wrist,net['offset']],
                         SwivelIn=net['layers'][0],SwivelHidden=net['layers'][1],SwivelOut=net['layers'][2])
        if a.who=='ms-color':a.profile['LittleFinger']=[[.803,.895,.021]]
    for tag,slug,prefix in [(opt.footing,'footing','Footing'),(opt.trunk,'trunk','Posture'),(opt.arms,'arms','ArmPath')]:
        if not tag:continue
        if not opt.motion:raise ValueError('Directional contacts require a calibrated motion rig')
        x=json.loads((W/'work'/tag/f'{a.who}-{slug}.json').read_text())
        assert len(x['layers'])==3
        a.profile[prefix+'Shape']=[x['mean'],x['limit'],[float(x.get('quiet',0.))],x.get('release',[])]
        for k,y in zip(['In','Hidden','Out'],x['layers']):a.profile[prefix+k]=y
        if x.get('cross'):
            assert slug=='footing'
            local=x['cross']
            a.profile['StepCrossing']=[local['metric'],local['limit'],*local['table']]
        if x.get('swing'):
            assert slug=='footing'
            a.profile['LegSwing']=x['swing']
        if x.get('plane'):
            assert prefix=='ArmPath'
            e=x['plane']
            a.profile['ArmPlane']=[e['metric'],[len(e['map']),e['cap']],*e['map']]
        if x.get('settle'):
            layers=x['settle']
            offsets=[layers[0]['metric']]
            for local in layers:
                assert local['metric']==offsets[0] and not local.get('gate')
                rows=local['map']
                offsets.append([len(rows),local['cap']])
                offsets.extend(rows)
            a.profile[prefix+'Local']=offsets
    a.settings['afterglow_segment_roll']=json.dumps(a.profile,separators=(',',':'),allow_nan=False)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--nape',action='store_true')
    p.add_argument('--fingers');p.add_argument('--girdle');p.add_argument('--corridor');p.add_argument('--carry',nargs=5,type=float)
    p.add_argument('tag');p.add_argument('output');p.add_argument('--pads')
    p.add_argument('--footing');p.add_argument('--trunk');p.add_argument('--arms')
    p.add_argument('--motion');p.add_argument('--shoulder');p.add_argument('--tuning',type=float,nargs=8)
    opt=p.parse_args()
    target=W/opt.output
    target.mkdir(exist_ok=True)
    for who in PAIR:
        glb=target/(who+'.glb')
        if glb.exists():raise FileExistsError(glb)
        a=Model(who,opt.tag,weld=False)
        update(a,opt)
        print(who,a.g.save(glb),flush=True)
        del a
