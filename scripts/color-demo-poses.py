"""Bake comparison frames from identical joint transforms with each GLB's own morphs and DQS."""

import sys

import numpy as np
from color_finish import WORK, Actor, norm, skin

SHOTS = [
    ("standing-lateral", 0.0, 9.0, 1.19, -18, 6, 0.00, 0.110),
    ("hammer-curl", 0.0, 9.0, 0.82, -44, -25, -0.165, 0.027),
    ("standing-overhead", 0.0, 9.0, 0.91, 27, 56, 0.095, 0.179),
    ("front-squat", 0.0, 9.0, 1.10, 59, 88, 0.00, 0.00),
    ("front-squat", 0.0, 9.0, 2.13, 38, 5, 0.00, 0.00),
]
N = 48
PRIORITY = [i * N + j for i in range(len(SHOTS)) for j in (0, 25, 47)]


def motion(a, folder):
    a.motions()
    frames = []
    for k, (label, start, end, scale, az0, az1, x, y) in enumerate(SHOTS):
        src = next(v for name, v in a.exercises.items() if label in name)
        spine = a.joints.index("Spine2")
        # Preserve the full lower-body motion in a fixed heading, including torso tilt.
        axis = src[0, spine, :3, 0]
        ang = np.arctan2(axis[2], axis[0])
        orient = np.eye(4)
        orient[:3, :3] = skin.rot(np.array([0.0, 1.0, 0.0]), np.degrees(ang))
        for j, t in enumerate(np.linspace(start, end, N)):
            i = min(len(src) - 2, int(t))
            m = a.tween(src[i], src[i + 1], t - i)
            if k < 3:
                m = np.linalg.inv(m[spine]) @ m
                center = [x, -a.jp[spine, 2] - 0.015, a.jp[spine, 1] + y]
            else:
                m = orient @ m
                head = (m[:, :3, :3] @ a.jp[:, :, None])[:, :, 0] + m[:, :3, 3]
                hip = head[a.joints.index("Hips")]
                knee = (head[a.joints.index("LeftLeg")] + head[a.joints.index("RightLeg")]) * 0.5
                root = (hip + knee) * 0.5
                center = (
                    [root[0], -root[2], root[1] + 0.012]
                    if k == 3
                    else [0, 0, 0.92 if a.who == "mr-color" else 0.885]
                )
            frames.append((m, center, scale, az0 + (az1 - az0) * j / (N - 1)))
    mat, centers, scales, angles = zip(*frames)
    np.savez(
        folder / "motion.npz",
        mat=mat,
        names=a.joints,
        centers=centers,
        angles=angles,
        scales=scales,
        priority=PRIORITY,
    )
    return np.stack(mat)


def bake(a, tag, folder, M, order):
    # Unique skin influences are evaluated once per frame, then scattered to split vertices.
    attrs = np.column_stack((a.J, a.W, a.D))
    _, first, inv = np.unique(attrs, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    uv = a.attr("TEXCOORD_0")
    uv[:, 1] = 1 - uv[:, 1]
    materials = [a.g.gltf["materials"][pr["material"]]["name"] for pr in a.ps]
    ids = np.repeat(
        np.arange(len(a.ps)), [a.g.gltf["accessors"][pr["indices"]]["count"] // 3 for pr in a.ps]
    )
    np.savez(
        folder / (tag + "-mesh.npz"), f=a.F.astype("i"), uv=uv, mat=ids.astype("i"), materials=materials
    )
    w = np.stack([a.weights(m) for m in M])
    keys = {}
    for k, name in enumerate(a.names):
        if w[:, k].max() < 1e-6:
            continue
        v, n = a.morph(name), a.morph(name, "NORMAL")
        nz = np.flatnonzero((v != 0).any(1) | (n != 0).any(1))
        keys[k] = nz, v[nz], n[nz]
    np.savez(folder / (tag + "-weights.npz"), names=a.names, w=w)
    print(a.who, tag, len(first), "skin maps", flush=True)
    for i in order:
        out = folder / f"{tag}-{i:03}.npz"
        m = M[i]
        p, nr = a.P.copy(), a.N.copy()
        for k, (idx, v, n) in keys.items():
            if w[i, k] > 1e-6:
                p[idx] += w[i, k] * v
                nr[idx] += w[i, k] * n
        A, b = skin.skin_maps(a.J[first], a.W[first], m, a.D[first])
        mat = A[inv]
        p = np.einsum("nij,nj->ni", mat, p) + b[inv]
        nr = norm(np.einsum("nij,nj->ni", mat, nr))

        def blender(v):
            return np.column_stack((v[:, 0], -v[:, 2], v[:, 1])).astype("f")

        tmp = out.with_suffix(".writing.npz")
        np.savez(tmp, v=blender(p), n=blender(nr))
        tmp.replace(out)
    print(tag, len(order), "done", flush=True)


if __name__ == "__main__":
    for who in [arg for arg in sys.argv[1:] if not arg.startswith("--")] or ["mr-color", "ms-color"]:
        folder = WORK / "demo" / who
        folder.mkdir(exist_ok=True, parents=True)
        actors = [Actor(WORK / tag / f"{who}.glb") for tag in ["before", "after"]]
        M = motion(actors[0], folder)
        # For the native player only the poses, coefficients and verification
        # samples are needed. The optional full cache is for offline rendering.
        order = (
            [0, 25, 73, 121, 169, 217]
            if "--checks" in sys.argv
            else PRIORITY + [i for i in range(len(M)) if i not in PRIORITY]
        )
        for a, tag in zip(actors, ["before", "after"]):
            bake(a, tag, folder, M, order)
