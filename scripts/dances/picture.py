"""Contact sheets of a dance: the moves in rows, their counts in columns."""
import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

from dancer import COUNT, RIG

ROOT = Path(__file__).resolve().parents[2]
BODY = ROOT / 'assets/reference/motion-candidates/canonical-rig.glb'
# How a dancer looks on a style's card: colours, picture size and where the camera stands.
CARD = {'body': (.9, .93, 1, 1), 'look': (.36, .5, .85, 1), 'shoes': (.16, .2, .34, 1)}
CARD_SIZE, CARD_VIEW = (144, 176), {'scale': 2.3, 'centre': .93}


def body(dancer):
    """The reference body, bound to the dance rig."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(BODY))
    fresh = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in fresh if o.type == 'MESH' and o.vertex_groups]
    for mesh in meshes:
        place = mesh.matrix_world.copy()
        for modifier in list(mesh.modifiers):
            mesh.modifiers.remove(modifier)
        mesh.parent = None
        mesh.matrix_world = place
        binding = mesh.modifiers.new('Dance', 'ARMATURE')
        binding.object = dancer.object
        mesh.color = (.8, .8, .84, 1)
        if 'shoes' in mesh.name:
            mesh.color = (.25, .32, .5, 1)
        elif 'look' in mesh.name:
            mesh.color = (.42, .5, .72, 1)
    for ob in fresh:
        if ob not in meshes:
            bpy.data.objects.remove(ob)
    return meshes


def studio(width, height, scale=2.35, yaw=0, centre=1.0):
    scene = bpy.context.scene
    scene.render.engine = 'BLENDER_WORKBENCH'
    shading = scene.display.shading
    shading.light, shading.color_type, shading.show_shadows, shading.show_cavity = 'STUDIO', 'OBJECT', False, True
    scene.display.render_aa = '5'
    scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = width, height, 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = 'PNG'
    data = bpy.data.cameras.new('Camera')
    data.type, data.ortho_scale = 'ORTHO', scale
    camera = bpy.data.objects.new('Camera', data)
    scene.collection.objects.link(camera)
    a = math.radians(yaw)
    camera.location = (6 * math.sin(a), -6 * math.cos(a), centre + .54)
    camera.rotation_euler = (math.pi / 2 - .09, 0, a)
    scene.camera = camera
    return camera


def pixels(path):
    image = bpy.data.images.load(str(path), check_existing=False)
    w, h = image.size
    data = np.empty(w * h * 4, np.float32)
    image.pixels.foreach_get(data)
    bpy.data.images.remove(image)
    return data.reshape(h, w, 4)[::-1]


def sheets(dancer, moves, folder, style, frames=8):
    folder.mkdir(parents=True, exist_ok=True)
    body(dancer)
    size = (212, 212)
    camera = studio(*size, scale=2.12, centre=.94)
    scene, ob, rows, temporary = bpy.context.scene, dancer.object, [], folder / f'.{style}.png'
    scene.render.filepath = str(temporary)
    for spec, action in moves:
        ob.animation_data.action, ob.animation_data.action_slot = action, action.slots[0]
        # A move that repeats on the other side only needs its first half looked at.
        n = spec['counts'] * COUNT * (.5 if spec.get('mirrored') else 1)
        row = []
        for i in range(frames):
            scene.frame_set(int(n * i / frames))
            bpy.ops.render.render(write_still=True)
            picture = pixels(temporary)
            row.append(picture[..., :3] * picture[..., 3:] + np.array([.13, .14, .17]) * (1 - picture[..., 3:]))
        rows.append(np.concatenate(row, 1))
    sheet = np.concatenate(rows, 0)
    for r in range(len(rows)):
        sheet[r * size[1]] = .35
    save(sheet, folder / f'{style}.png')
    temporary.unlink(missing_ok=True)


def strip(dancer, poster, folder, style, frames=48):
    """Eight counts of a style in one row of pictures, see-through, for its card in the studio."""
    folder.mkdir(parents=True, exist_ok=True)
    meshes = body(dancer)
    studio(*CARD_SIZE, **CARD_VIEW)
    for mesh in meshes:
        mesh.color = CARD['shoes' if 'shoes' in mesh.name else 'look' if 'look' in mesh.name else 'body']
    scene, ob, row = bpy.context.scene, dancer.object, []
    spec, action = poster
    temporary = folder / f'.{style}.png'
    scene.render.filepath = str(temporary)
    ob.animation_data.action, ob.animation_data.action_slot = action, action.slots[0]
    for i in range(frames):
        at = 8 * COUNT * i / frames
        scene.frame_set(int(at), subframe=at % 1)
        bpy.ops.render.render(write_still=True)
        row.append(pixels(temporary))
    save(np.concatenate(row, 1), folder / f'{style}.png')
    temporary.unlink(missing_ok=True)


def save(sheet, path):
    h, w = sheet.shape[:2]
    if sheet.shape[2] == 3:
        sheet = np.concatenate([sheet, np.ones((h, w, 1))], 2)
    image = bpy.data.images.new('sheet', w, h, alpha=True)
    image.pixels.foreach_set(sheet[::-1].astype(np.float32).ravel())
    image.filepath_raw, image.file_format = str(path), 'PNG'
    image.save()
    bpy.data.images.remove(image)
