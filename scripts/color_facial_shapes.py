"""Portable facial shapes for the Color dancers; never saves the source scene."""
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import barycentric_transform


def coordinates(mesh):
    values = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get('co', values)
    return values.reshape(-1, 3)


def install_shapes(obj, deltas):
    if not deltas:
        return
    base = coordinates(obj.data)
    obj.shape_key_add(name='Basis', from_mix=False)
    for name, delta in deltas.items():
        key = obj.shape_key_add(name=name, from_mix=False)
        key.data.foreach_set('co', (base + delta).ravel())
        key.value = 0


def bake_shapes(obj, graph, authored=False):
    """Evaluate skin/sculpt detail at every shape, preserving identical topology."""
    keys = obj.data.shape_keys
    controls = {}
    if keys:
        if authored and 'Eye_Blink_L' in keys.key_blocks:
            controls = {
                'BlinkLeft': {'Eye_Blink_L': 1 - keys.key_blocks['Eye_Blink_L'].value},
                'BlinkRight': {'Eye_Blink_R': 1 - keys.key_blocks['Eye_Blink_R'].value},
                'Smile': {'Mouth_Smile_L': .50, 'Mouth_Smile_R': .50},
                'CheekRaise': {'Cheek_Raise_L': .22, 'Cheek_Raise_R': .22},
                'BrowRelax': {'Brow_Raise_Inner_L': .10, 'Brow_Raise_Inner_R': .10,
                              'Brow_Raise_Outer_L': .06, 'Brow_Raise_Outer_R': .06},
            }
        elif not authored:
            controls = {key.name: {key.name: 1} for key in keys.key_blocks[1:]}
    graph.update()
    base = bpy.data.meshes.new_from_object(obj.evaluated_get(graph), preserve_all_data_layers=True, depsgraph=graph)
    neutral = coordinates(base)
    deltas = {}
    for name, values in controls.items():
        original = {key: keys.key_blocks[key].value for key in values}
        for key, value in values.items():
            keys.key_blocks[key].value = original[key] + value
        graph.update()
        sampled = bpy.data.meshes.new_from_object(obj.evaluated_get(graph), preserve_all_data_layers=True, depsgraph=graph)
        assert len(sampled.vertices) == len(base.vertices), f'{obj.name}: changing facial topology'
        deltas[name] = coordinates(sampled) - neutral
        bpy.data.meshes.remove(sampled)
        for key, value in original.items():
            keys.key_blocks[key].value = value
        graph.update()
    return base, deltas


def world_coordinates(obj):
    matrix = np.array(obj.matrix_world)
    return coordinates(obj.data) @ matrix[:3, :3].T + matrix[:3, 3]


def prepare_ms_face(meshes):
    """Fit sliding lids to the existing eye/lash contours, with head skin UVs.

    The source's eye holes are alpha cutouts. Moving surrounding skin cannot
    close them, so the lids need their own opaque surface. All measurements
    come from the installed sculpt, in metres, rather than a face overlay.
    """
    head = next(obj for obj in meshes if obj.name == 'Head')
    lashes = next(obj for obj in meshes if obj.name == 'Lashes')
    eyes = next(obj for obj in meshes if obj.name == 'Eyes')
    hp, lp, ep = (world_coordinates(obj) for obj in (head, lashes, eyes))
    head.data.calc_loop_triangles()
    triangles = list(head.data.loop_triangles)
    tree = BVHTree.FromPolygons(hp.tolist(), [list(t.vertices) for t in triangles], all_triangles=True)
    uv = head.data.uv_layers.active.data
    images = {n.image.name: n.image for n in head.data.materials[0].node_tree.nodes if n.type == 'TEX_IMAGE' and n.image}
    alpha_image, color_image = images['alpha.png'], images['color.png']
    image_pixels = {}
    for image in [alpha_image, color_image]:
        values = np.empty(image.size[0] * image.size[1] * 4, dtype=np.float32)
        image.pixels.foreach_get(values)
        image_pixels[image.name] = values.reshape(image.size[1], image.size[0], 4)

    def pixel(image, texcoord):
        w, h = image.size
        x, y = int(texcoord[0] * w) % w, int(texcoord[1] * h) % h
        return image_pixels[image.name][y, x]

    def skin_uv(point, direction):
        # The sculpt retains a painted eye underneath its alpha hole. Sample
        # opaque skin beyond the liner, otherwise a closed lid shows that eye.
        for extra in [0, .002, .004, .006, .009, .012]:
            query = Vector(point) + Vector((0, 0, extra * direction))
            hit, _, index, _ = tree.find_nearest(query)
            tri = triangles[index]
            result = tuple(barycentric_transform(hit, *(Vector(hp[i]) for i in tri.vertices),
                                                *(Vector((*uv[i].uv, 0)) for i in tri.loops))[:2])
            color = pixel(color_image, result)
            if pixel(alpha_image, result)[0] > .98 and color[0] > .18 and color[1] > .07:
                return result
        raise ValueError(f'No opaque eyelid skin near {point}')

    # Every connected lash strip has five vertices from root to tip. The
    # material, rather than its polygon order, identifies upper/lower lashes.
    upper_vertices = set()
    for polygon in lashes.data.polygons:
        if 'upper' in lashes.data.materials[polygon.material_index].name.lower():
            upper_vertices.update(polygon.vertices)
    roots = np.arange(0, len(lp), 5)
    upper = np.array([int(i) in upper_vertices for i in roots])
    lash_deltas = {name: np.zeros_like(coordinates(lashes.data)) for name in ['BlinkLeft', 'BlinkRight']}
    head_deltas = {}
    vertices, closed, faces, texcoords, sides = [], [], [], [], []
    columns, rows = 65, 9
    for sign, side in [(1, 'Left'), (-1, 'Right')]:
        selected = lp[roots, 0] * sign > 0
        top = lp[roots[selected & upper]]
        bottom = lp[roots[selected & ~upper]]
        assert len(top) > 20 and len(bottom) > 20, 'Missing authored lash contours'
        top = top[np.argsort(top[:, 0])]
        bottom = bottom[np.argsort(bottom[:, 0])]
        # Extrapolate the short missing corner portions of the lash strips.
        top_curve = np.polynomial.Polynomial.fit(top[:, 0], top[:, 2], 4).convert()
        bottom_curve = np.polynomial.Polynomial.fit(bottom[:, 0], bottom[:, 2], 4).convert()
        roots_x = (top_curve.convert() - bottom_curve.convert()).roots()
        lo = min(top[0, 0], bottom[0, 0]) - .0015
        hi = max(top[-1, 0], bottom[-1, 0]) + .0015
        corner = sorted(r.real for r in roots_x if abs(r.imag) < 1e-6 and lo - .004 < r.real < hi + .004)
        if len(corner) >= 2:
            lo, hi = corner[0] - .0005, corner[-1] + .0005
        eye = ep[ep[:, 0] * sign > 0]
        # Eye grid samples nearest the opening, excluding the recessed skirt.
        cx = (lo + hi) / 2
        cz = float(np.mean(top[:, 2]) + np.mean(bottom[:, 2])) / 2
        near = eye[(abs(eye[:, 0] - cx) < .018) & (abs(eye[:, 2] - cz) < .006) & (eye[:, 1] < -.145)]

        def terms(x, z):
            x, z = x - cx, z - cz
            return np.array([np.ones_like(x), x, z, x*x, z*z, x*z, x*x*x, x*x*x*x]).T

        fit = np.linalg.lstsq(terms(near[:, 0], near[:, 2]), near[:, 1], rcond=None)[0]

        def surface_y(x, z):
            return terms(np.asarray(x), np.asarray(z)) @ fit - .0012

        # Bring the original painted lid margins together too. Leaving the
        # head static would retain an open-eye outline around a closed lid.
        hx, hy, hz = hp.T
        clipped_x = np.clip(hx, lo, hi)
        ztop, zbottom = top_curve(clipped_x), bottom_curve(clipped_x)
        meeting = zbottom * .78 + ztop * .22
        outside_z = np.maximum(np.maximum(hz - ztop, zbottom - hz), 0)
        outside_x = np.maximum(np.maximum(lo - hx, hx - hi), 0)
        def fade(distance, width):
            u = np.clip(distance / width, 0, 1)
            return 1 - u*u*(3 - 2*u)
        influence = fade(outside_z, .011) * fade(outside_x, .003) * np.clip((-hy - .12)/.025, 0, 1)
        shifted_z = hz + (meeting - hz) * influence
        delta = np.zeros_like(hp)
        delta[:, 2] = shifted_z - hz
        target_y = surface_y(clipped_x, np.clip(shifted_z, zbottom - .003, ztop + .003))
        delta[:, 1] = np.clip(target_y - hy, -.008, 0) * influence
        head_deltas['Blink'+side] = (delta @ np.linalg.inv(np.array(head.matrix_world)[:3, :3]).T).astype(np.float32)

        for is_upper in [True, False]:
            base = len(vertices)
            for x in np.linspace(lo, hi, columns):
                zt, zb = float(top_curve(x)), float(bottom_curve(x))
                if zt < zb:
                    zt = zb = (zt + zb) / 2
                seam = zb * .78 + zt * .22
                rim = zt if is_upper else zb
                direction = 1 if is_upper else -1
                for r in range(rows):
                    u = r / (rows - 1)
                    # The open strip rests over opaque skin outside the hole.
                    opened_z = rim + direction * (.0014 * (1 - u) - .00015 * u)
                    closed_z = rim + direction * .0014 * (1 - u) + (seam - rim) * u
                    vertices.append((x, surface_y(x, opened_z), opened_z))
                    closed.append((x, surface_y(x, closed_z) - .00015 * np.sin(np.pi*u), closed_z))
                    texcoords.append(skin_uv((x, surface_y(x, rim + direction*.004), rim + direction*(.0035 + .004*(1-u))), direction))
                    sides.append(side)
            for c in range(columns - 1):
                for r in range(rows - 1):
                    a = base + c*rows + r
                    face = (a, a+rows, a+rows+1, a+1)
                    faces.append(face if is_upper else tuple(reversed(face)))
        for index in roots[selected]:
            x, _, z = lp[index]
            seam = float(bottom_curve(x)) * .78 + float(top_curve(x)) * .22
            delta = np.array([0, surface_y(x, seam) - lp[index, 1], seam - z])
            # Rotate lash tips down during closure, preserving their curl.
            for offset in range(5):
                target = lp[index+offset] + delta
                target[2] -= (lp[index+offset, 2] - z) * .8
                local = np.linalg.inv(np.array(lashes.matrix_world)[:3, :3]) @ (target - lp[index+offset])
                lash_deltas['Blink'+side][index+offset] = local

    mesh = bpy.data.meshes.new('Dance fitted eyelids')
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    lids = bpy.data.objects.new('Dance eyelids', mesh)
    bpy.context.scene.collection.objects.link(lids)
    layer = mesh.uv_layers.new(name='UVMap')
    for polygon in mesh.polygons:
        polygon.use_smooth = True
        for loop in polygon.loop_indices:
            layer.data[loop].uv = texcoords[mesh.loops[loop].vertex_index]
    material = head.data.materials[0].copy()
    material.name = 'MsColor eyelid skin'
    mesh.materials.append(material)
    lids.vertex_groups.new(name='CC_Base_Head').add(list(range(len(vertices))), 1, 'REPLACE')
    delta = np.array(closed, dtype=np.float32) - np.array(vertices, dtype=np.float32)
    install_shapes(lids, {'Blink'+side: delta * np.array([s == side for s in sides])[:, None] for side in ['Left', 'Right']})
    install_shapes(lashes, lash_deltas)
    meshes.append(lids)

    # A small lift at the mouth corners and cheeks, softly fading into the
    # sculpt. Keep the lips together and exclude the back of the head.
    front = np.clip((-hp[:, 1] - .10) / .035, 0, 1)
    x, z = hp[:, 0], hp[:, 2]
    smile = np.exp(-((abs(x) - .023)/.014)**2 - ((z - 1.604)/.018)**2) * front
    cheek = np.exp(-((abs(x) - .041)/.018)**2 - ((z - 1.642)/.022)**2) * front
    brow = np.exp(-((abs(x) - .038)/.021)**2 - ((z - 1.710)/.011)**2) * front
    inverse = np.linalg.inv(np.array(head.matrix_world)[:3, :3])
    deltas = dict(head_deltas)
    for name, weight, lift in [('Smile', smile, .0028), ('CheekRaise', cheek, .0012), ('BrowRelax', brow, .0007)]:
        change = np.zeros_like(hp)
        change[:, 2] = weight * lift
        if name == 'Smile':
            change[:, 0] = np.sign(x) * weight * .0008
        deltas[name] = (change @ inverse.T).astype(np.float32)
    install_shapes(head, deltas)
