"""Tangent frames for GLB materials using normal maps. Run after all UV edits."""

import numpy as np
from color_finish import norm, put


def tangents(g):
    rig = next(
        n for n in g.gltf["nodes"] if n.get("extras", {}).get("afterglow_anatomy") == "cc4-dance-v2"
    )
    rig["extras"]["afterglow_front_face"] = "ccw"
    for i, mat in enumerate(g.gltf["materials"]):
        if i < 5 or mat["name"] in (
            "Dance MsColor head",
            "Dance MsColor eyelid skin",
            "MsColor neck skin",
        ):
            mat["extras"]["afterglow_specular_strength"] = 0.74
    for mesh in g.gltf["meshes"]:
        for pr in mesh["primitives"]:
            mat = g.gltf["materials"][pr["material"]]
            if "normalTexture" not in mat:
                continue
            a = pr["attributes"]
            p, n, uv = [g.accessor(a[k]).astype(float) for k in ("POSITION", "NORMAL", "TEXCOORD_0")]
            tri = g.accessor(pr["indices"]).reshape(-1, 3)
            i, j, k = tri.T
            x, y = p[j] - p[i], p[k] - p[i]
            du, dv = uv[j] - uv[i], uv[k] - uv[i]
            det = du[:, 0] * dv[:, 1] - du[:, 1] * dv[:, 0]
            # Accumulate angle-weighted, normalized face derivatives on each UV island.
            deriv = np.stack(
                (x * dv[:, 1, None] - y * du[:, 1, None], y * du[:, 0, None] - x * dv[:, 0, None]),
                axis=1,
            )
            deriv = norm(deriv) * np.sign(det[:, None, None])
            tb = np.zeros((len(p), 2, 3))
            for v, w, z in ((i, j, k), (j, k, i), (k, i, j)):
                angle = np.arccos(np.clip((norm(p[w] - p[v]) * norm(p[z] - p[v])).sum(1), -1, 1))
                np.add.at(tb, v, deriv * angle[:, None, None])
            t, b = tb[:, 0], tb[:, 1]
            normal = norm(n)
            t = t - normal * (normal * t).sum(1, keepdims=True)
            empty = np.linalg.norm(t, axis=1) < 1e-8
            axes = np.eye(3)[np.abs(normal[empty]).argmin(1)]
            t[empty] = np.cross(axes, normal[empty])
            t = norm(t)
            # Stored glTF V grows down the image. These tangent-space normal
            # maps have green pointing up. Match the UV basis used by the
            # sculpt/bake in Blender, including the mirrored islands. With
            # explicit tangents both runtimes use cross(N, T) * tangent.w.
            handed = np.where((np.cross(normal, t) * -b).sum(1) < 0, -1, 1)
            assert np.allclose(np.linalg.norm(t, axis=1), 1) and np.max(abs((t * n).sum(1))) < 1e-5
            a["TANGENT"] = put(g, np.c_[t, handed])
