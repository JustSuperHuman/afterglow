"""Translate the GLB rig contract to built-in Blender expression drivers.
All variables read either FK/IK transforms or ordinary RNA properties.
The resulting file needs no registered Python namespace or external scripts.
"""
import json
from mathutils import Matrix,Vector
import bpy

def install_pose(rig,body,helper,prop,control,make_driver,var_quaternion,dot_expr,share):
    basis=Matrix(((1,0,0),(0,0,1),(0,-1,0))) @ rig.matrix_world.to_3x3().normalized()
    def frame(name):
        return basis @ rig.data.bones[name].matrix_local.to_3x3().normalized()
    def origin(name):
        return basis @ rig.data.bones[name].head_local
    def scalar(owner,key,expression,**variables):
        assert len(expression)<255
        control(owner,key,expression,variables)
        return prop(owner,key)

    def channel(name,path,k,expression,**params):
        driver=rig.pose.bones[name].driver_add(path,k).driver
        driver.type='SCRIPTED'
        for key,value in params.items():
            var=driver.variables.new()
            var.name=key
            var.type='SINGLE_PROP'
            var.targets[0].id=value[0]
            var.targets[0].data_path=value[1]
        driver.expression=expression
        assert len(expression)<255

    def vector_expr(row):
        return '+'.join(f'({v:.10g})*{c}' for v,c in zip(row,'xyz'))
    def local(dst,refs):
        rig.pose.bones[dst].rotation_mode='QUATERNION'
        channel(dst,'rotation_quaternion',0,'w',w=refs[0])
        for k,row in enumerate(frame(dst).transposed()):
            channel(dst,'rotation_quaternion',k+1,vector_expr(row),**dict(zip('xyz',refs[1:])))
    def times(out,name,u,v):
        inputs={**dict(zip('wxyz',u)),**dict(zip('abcd',v))}
        expr=['w*a-x*b-y*c-z*d','w*b+x*a+y*d-z*c','w*c+y*a+z*b-x*d','w*d+z*a+x*c-y*b']
        return [scalar(out,name+t,ex,**inputs) for t,ex in zip('WXYZ',expr)]
    def rotation(out,name,axis,rad,sign=1):
        return [scalar(out,name+'W','cos(a*.5)',a=rad)]+[
            scalar(out,name+c,f'({k*sign:.10g})*sin(a*.5)',a=rad) for k,c in zip(axis,'XYZ')]
    def inverse_root(out,name,q):
        return [scalar(out,name+'W','sqrt(.5*(1+abs(w)))',w=q[0])]+[
             scalar(out,name+c,'(-v if w>=0 else v)/sqrt(2*(1+abs(w)))',w=q[0],v=var)
             for c,var in zip('XYZ',q[1:])]

    channels={}
    def source(name):
        if name in channels:return channels[name]
        out=helper('Pose · '+name)
        for key,expr in zip('WXYZ',['qw']+[dot_expr(v) for v in frame(name)]):
            d=control(out,key,expr,{})
            var_quaternion(d,name)
        q=[prop(out,k) for k in 'WXYZ']
        channels[name]=(out,q)
        return out,q

    terms=[['1-2*(y*y+z*z)','2*(x*y-w*z)','2*(x*z+w*y)'],
           ['2*(x*y+w*z)','1-2*(x*x+z*z)','2*(y*z-w*x)'],
           ['2*(x*z-w*y)','2*(y*z+w*x)','1-2*(x*x+y*y)']]
    cache={}
    def entry(name,axis,to):
        label=(name,axis,to)
        if label not in cache:
            node,refs=source(name)
            cache[label]=scalar(node,'M'+str(to)+str(axis),terms[to][axis],**dict(zip('wxyz',refs)))
        return cache[label]

    anchors={}
    def marker(label,parent,offset):
        # Use squared distance identities. These bone-parented points keep
        # all drivers simple and safe to evaluate with auto-execution off.
        if label not in anchors:
            mark=helper('Hip guide · '+label)
            mark.parent=rig
            mark.parent_type='BONE'
            mark.parent_bone=parent
            bpy.context.view_layer.update()
            mark.matrix_world=Matrix.Translation(rig.matrix_world@rig.pose.bones[parent].head+Vector(offset))
            bpy.context.view_layer.update()
            anchors[label]=mark
        return anchors[label]

    def pressure_driver(key,shape):
        side='Left' if key['joint']=='LeftUpLeg' else 'Right'
        thigh,knee,ankle=[side+s for s in ('UpLeg','Leg','Foot')]
        low=marker('Seat','Hips',(0,0,-.38))
        hub=helper('Knee relief · '+side)
        fold=scalar(hub,'Flexion','max(0,min(1,((a*a+b*b-c*c)/max(2*a*b,1e-9)-.903)/.035))',
            a=(thigh,knee),b=(knee,ankle),c=(thigh,ankle))
        down=scalar(hub,'Alignment','max(0,min(1,((a*a+b*b-c*c-d*d)/max(2*e*f,1e-9)-.11)/.79))',
            a=(knee,'Hips'),b=(thigh,low),c=(knee,low),d=(thigh,'Hips'),e=(thigh,knee),f=('Hips',low))
        make_driver(shape,'value','a*a*(3-2*a)*b*b*(3-2*b)',dict(a=fold,b=down))

    knee_poles={}
    def direction_driver(key,shape):
        side='Left' if key['joint']=='LeftUpLeg' else 'Right'
        if side not in knee_poles:
            hub=helper('Knee alignment · '+side)
            thigh,knee,ankle=[side+t for t in ('UpLeg','Leg','Foot')]
            low=marker('Seat','Hips',(0,0,-.38))
            fold=scalar(hub,'Cosine','(a*a+b*b-c*c)/max(2*a*b,1e-9)',
                a=(thigh,knee),b=(knee,ankle),c=(thigh,ankle))
            deep=scalar(hub,'Fold','max(0,min(1,(a-.884)/.043))',a=fold)
            gate=scalar(hub,'Down','max(0,min(1,((a*a+b*b-c*c-d*d)/max(2*e*f,1e-9)-.41)/.54))',
                a=(knee,'Hips'),b=(thigh,low),c=(knee,low),d=(thigh,'Hips'),e=(thigh,knee),f=('Hips',low))
            load=scalar(hub,'Pressure','a*a*(3-2*a)*b*b*(3-2*b)',a=deep,b=gate)
            # Dot products formed with paired bind-X markers. These follow
            # world transforms and actor scale even with auto-execution off.
            def component(name):
                neg=marker(name+'-X',name,(-.33,0,0))
                pos=marker(name+'+X',name,(.33,0,0))
                return scalar(hub,name+'X',
                    '((a*a-b*b-c*c+d*d)/max(g,1e-9)+(c*c-d*d-e*e+f*f)/max(h,1e-9))/max(2*i,1e-9)',
                    a=(thigh,neg),b=(thigh,pos),c=(knee,neg),d=(knee,pos),
                    e=(ankle,neg),f=(ankle,pos),g=(thigh,knee),h=(knee,ankle),i=(neg,pos))
            H=scalar(hub,'Direction','(u+.26*v-.13*w)/(.42*sqrt(max(2-2*f,1e-12)))',
                     u=component('Hips'),v=component(thigh),w=component(knee),f=fold)
            knee_poles[side]=(load,H,hub)
        load,H,hub=knee_poles[side]
        sign=1 if (side=='Left')==(key['mode']=='kneeMedial') else -1
        pos=scalar(hub,key['mode'],f'max(0,min(1,{sign}*h))',h=H)
        make_driver(shape,'value','p*a*a*(3-2*a)',dict(p=load,a=pos))

    def air_driver(key,shape):
        left=key['joint']=='LeftUpLeg'
        side='Left' if left else 'Right'
        other='RightFoot' if left else 'LeftFoot'
        thigh,knee,ankle=[side+s for s in ('UpLeg','Leg','Foot')]
        low=marker('Low','CC_Base_BoneRoot',(0,0,-.5))
        high=marker('High','CC_Base_BoneRoot',(0,0,.5))
        lean=marker(side,'Hips',(.1 if left else -.1,0,-.25))
        hub=helper('Hip relief · '+side)
        length=(rig.matrix_world.to_3x3()@(rig.data.bones['LeftUpLeg'].head_local-rig.data.bones['LeftLeg'].head_local)).length
        lift=scalar(hub,'Lift',f'max(0,min(1,((a*a-b*b-c*c+d*d)*{.5*length:.12g}/max(e*f,1e-9)-.285)/.185))',
            a=(ankle,low),b=(ankle,high),c=(other,low),d=(other,high),e=(low,high),f=('LeftUpLeg','LeftLeg'))
        fold=scalar(hub,'Flexion','max(0,min(1,(.18-(c*c-a*a-b*b)/max(2*a*b,1e-9))/.51))',
            a=(thigh,knee),b=(knee,ankle),c=(thigh,ankle))
        upper=scalar(hub,'Alignment','(a*a+b*b-c*c-d*d)/max(2*e*f,1e-9)',
            a=(knee,'Hips'),b=(thigh,'Spine2'),c=(knee,'Spine2'),d=(thigh,'Hips'),e=(thigh,knee),f=('Hips','Spine2'))
        tuck=scalar(hub,'Tuck','max(0,min(1,(.36+u+sqrt(1.16)*(a*a+b*b-c*c)/max(2*a*b,1e-9))/.21))',
            u=upper,a=('Hips','Spine2'),b=('Hips',lean),c=('Spine2',lean))
        make_driver(shape,'value','a*a*(3-2*a)*b*b*(3-2*b)*c*c*(3-2*c)',dict(a=lift,b=fold,c=tuck))

    profile=json.loads(next(o['afterglow_segment_roll'] for o in bpy.data.objects if 'afterglow_segment_roll' in o))
    keys=body.data.shape_keys.key_blocks
    for key in json.loads(body['afterglow_pose_response']):
        axis,to=key['axis'],key['to']
        shape=keys[key['shape']]
        if key.get('mode') in ('kneeMedial','kneeLateral'):
            direction_driver(key,shape)
            continue
        if key.get('mode')=='kneePressure':
            pressure_driver(key,shape)
            continue
        if key.get('mode')=='hipAir':
            air_driver(key,shape)
            continue
        shape.slider_min=-1
        shape.slider_max=1
        params={'v':entry(key['joint'],axis,to)}
        expr='(.5*(1-v))' if axis==to else 'v'
        if key.get('gate'):
            params['g']=entry(key['gate'],key['along'],key['along'])
            expr+='*.25*(1-g)*(1-g)'
        make_driver(shape,'value',expr,params)

    def twist(out,name,src,axis):
        q=source(src)[1]
        return scalar(out,name,'2*atan2((1 if w>=0 else -1)*('+vector_expr(axis)+'),max(abs(w),1e-9))',
                     **dict(zip('wxyz',q)))

    for side in ['Left','Right']:
        cc='CC_Base_'+side[0]+'_'
        share(cc+'ToeBaseShareBone',side+'ToeBase',1)
        for knee in [False,True]:
            first,second,tip=[side+k for k in (('UpLeg','Leg','Foot') if knee else ('Arm','ForeArm','Hand'))]
            hinge=cc+('Knee' if knee else 'Elbow')+'ShareBone'
            out=helper('Pole · '+second)
            upper,lower=('Thigh','Calf') if knee else ('Upperarm','Forearm')
            steering=profile['bendPlane'][int(knee)]
            axis=(origin(tip)-origin(second)).normalized()
            # These Color rigs have straight neutral limbs aligned to a cardinal axis.
            idx=1 if knee else 0
            sign=-1 if axis[idx]<0 else 1
            assert abs(sign-axis[idx])<1.e-5
            face=-1 if knee else 1
            pole_sign=face*sign*(1 if knee else -1)
            u=entry(second,idx,1-idx)
            v=entry(second,idx,2)
            t=scalar(out,'Weight','min(1,max(0,(1-d)/.24))',d=entry(second,idx,idx))
            pole=scalar(out,'Pole',f'atan2(({sign*pole_sign})*u,max(({sign*face})*v,.12)+.03)*t*t*(3-2*t)',u=u,v=v,t=t)
            roll=twist(out,'Roll',second,axis)
            correction=scalar(out,'Steer',f'({steering[4]})*p+({steering[5]})*r',p=pole,r=roll)
            inv=rotation(out,'Inverse',axis,roll,-1)
            swing=times(out,'Swing',source(second)[1],inv)
            half=inverse_root(out,'Return',swing)
            pose=times(out,'Local',times(out,'Offset',inv,half),rotation(out,'PoleRotation',axis,correction))
            local(hinge,pose)
            for n,(part,a,b) in enumerate([(upper,first,second),(lower,second,tip)]):
                shaft=(origin(b)-origin(a)).normalized()
                coat=helper('Roll · '+a)
                base=twist(coat,'Base',a,shaft)
                far=twist(coat,'Distal',b,shaft)
                for k in range(2):
                    dst=cc+part+'Twist0'+str(k+1)
                    p,q=profile[part]
                    theta=scalar(coat,'Roll'+str(k),f'({p[k]-1:.10g})*r+({q[k]:.10g})*d+({steering[n*2+k]:.10g})*s',
                                 r=base,d=far,s=pole)
                    if k==0:
                        first_angle=theta
                    else:
                        theta=scalar(coat,'Relative','b-a',a=first_angle,b=theta)
                        # The second pivot stays on the shaft even when its parent rolls.
                        offset=origin(dst)-origin(rig.data.bones[dst].parent.name)
                        B=frame(dst).transposed()
                        lateral=B@(offset-shaft*shaft.dot(offset))
                        tangent=B@shaft.cross(offset)
                        for i in range(3):
                            channel(dst,'location',i,f'({lateral[i]:.10g})*(cos(a)-1)-({tangent[i]:.10g})*sin(a)',a=first_angle)
                    rig.pose.bones[dst].rotation_mode='QUATERNION'
                    channel(dst,'rotation_quaternion',0,'cos(a*.5)',a=theta)
                    for j,x in enumerate(frame(dst).transposed()@shaft):
                        channel(dst,'rotation_quaternion',j+1,f'({x:.10g})*sin(a*.5)',a=theta)
