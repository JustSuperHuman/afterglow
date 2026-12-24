"""Physical studio lighting for the character turntables and animation proofs."""
import bpy,math
from mathutils import Vector

def aim(o,point):
    o.rotation_euler=(Vector(point)-o.location).to_track_quat('-Z','Y').to_euler()

def studio(size=1024,samples=22,gpu=True,aspect=1,back=True,exposure=-1.68):
    s=bpy.context.scene
    s.render.engine='CYCLES'
    s.cycles.samples=samples
    s.cycles.use_adaptive_sampling=True
    s.cycles.adaptive_threshold=.018 if samples>=72 else .030
    s.cycles.adaptive_min_samples=min(10 if samples>=72 else 5,samples)
    s.cycles.use_denoising=True
    s.cycles.max_bounces=6
    s.cycles.diffuse_bounces=2
    s.cycles.glossy_bounces=3
    s.cycles.transparent_max_bounces=22
    s.cycles.sample_clamp_indirect=7.
    if gpu:
        prefs=bpy.context.preferences.addons['cycles'].preferences
        prefs.compute_device_type='OPTIX'
        prefs.refresh_devices()
        if any(d.type=='OPTIX' for d in prefs.devices):
            for d in prefs.devices:d.use=d.type=='OPTIX'
            s.cycles.device='GPU'
    else:s.cycles.device='CPU'
    s.render.use_persistent_data=True
    s.render.resolution_x=size
    s.render.resolution_y=round(size/aspect)
    s.render.resolution_percentage=100
    s.render.film_transparent=False
    s.render.image_settings.file_format='PNG'
    s.render.image_settings.color_mode='RGB'
    s.render.image_settings.compression=10
    s.view_settings.view_transform='AgX'
    s.view_settings.look='AgX - Medium High Contrast'
    s.view_settings.exposure=exposure
    s.world=bpy.data.worlds.new('Slate skylight')
    s.world.use_nodes=True
    bg=s.world.node_tree.nodes['Background']
    bg.inputs[0].default_value=(.19,.224,.28,1.)
    bg.inputs[1].default_value=.26
    def soft(name,pos,power,color,w,h,target):
        d=bpy.data.lights.new(name,'AREA')
        d.shape='RECTANGLE'
        d.size=w
        d.size_y=h
        d.energy=power
        d.color=color
        d.spread=math.radians(128)
        o=bpy.data.objects.new(name,d)
        s.collection.objects.link(o)
        o.location=pos
        aim(o,target)
        return o
    soft('Octa · warm key',(-1.95,-2.06,3.57),226,(1.,.875,.74),1.8,2.2,(0,0,1.16))
    soft('Book · fill',(1.55,-2.45,1.63),65,(.79,.87,1.),1.5,2.1,(0,0,1.14))
    soft('Strip · silver',(1.25,1.28,2.33),152,(.72,.85,1.),.48,2.65,(0,0,1.10))
    soft('Strip · gold',(-1.92,.95,1.46),85,(1.,.73,.45),.43,2.45,(0,0,.97))
    soft('Grid · crown',(-.18,.23,3.68),66,(1.,.958,.90),1.2,1.4,(0,0,1.27))
    soft('Eye light',(.06,-1.83,1.97),6.4,(1.,.97,.92),.44,.23,(0,-.05,1.62))
    if back:
        # Continuous curved sweep. The shader stays neutral for both characters.
        pts=[(-12.,-.006),(1.8,-.006)]+[(1.8+2.1*math.sin(t*math.pi/48),-.006+2.1*(1.-math.cos(t*math.pi/48)))for t in range(1,25)]+[(3.9,11.)]
        vertices=[(x,y,z) for y,z in pts for x in (-14.,14.)]
        faces=[(2*i,2*i+1,2*i+3,2*i+2) for i in range(len(pts)-1)]
        m=bpy.data.meshes.new('Cyclorama')
        m.from_pydata(vertices,[],faces)
        ob=bpy.data.objects.new('Studio · graphite',m)
        s.collection.objects.link(ob)
        for poly in m.polygons:poly.use_smooth=True
        mat=bpy.data.materials.new('Charcoal')
        mat.use_nodes=True
        bsdf=mat.node_tree.nodes.get('Principled BSDF')
        bsdf.inputs['Base Color'].default_value=(.039,.055,.080,1)
        bsdf.inputs['Roughness'].default_value=.68
        m.materials.append(mat)
        pool=soft('Backdrop pool',(.56,1.25,1.12),154,(.51,.69,1.),1.7,1.5,(.58,3.9,1.13))
        pool.parent=ob
        pool.visible_camera=False
        ob.visible_shadow=False
        ob['cyclorama']=True
    cam=bpy.data.cameras.new('Studio lens')
    obj=bpy.data.objects.new('Film gate',cam)
    s.collection.objects.link(obj)
    s.camera=obj
    cam.clip_start=.04;cam.clip_end=50
    return s,obj

def angle(cam,center,azimuth,elevation,span,focal=86):
    a=math.radians(azimuth);b=math.radians(elevation)
    dist=focal/36*span
    for ob in bpy.context.scene.objects:
        if ob.get('cyclorama'): ob.rotation_euler.z=a
    cam.data.lens=focal
    cam.location=Vector(center)+Vector((math.sin(a)*math.cos(b),-math.cos(a)*math.cos(b),math.sin(b)))*dist
    aim(cam,center)
    cam.data.dof.focus_distance=dist
