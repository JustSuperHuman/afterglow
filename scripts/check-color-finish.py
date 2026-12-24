"""Independent geometry and shading check on a fixed sample of the supplied performances."""

import json
import sys

import numpy as np
from color_finish import WORK, Actor, norm, skin
from scipy.spatial import cKDTree


def check(a):
    a.weld()
    a.motions()
    p, e, lengths = a.p, a.edges, a.length
    # Omit tiny texture slivers. Measure strain against the actual undeformed surface.
    m = (lengths > 0.0015) & (lengths < 0.04)
    e, lengths = e[m], lengths[m]
    x, y, _z = p[e].mean(1).T
    x = abs(x)
    h = a.jp[a.joints.index("LeftArm"), 1]
    hand = a.jp[a.joints.index("LeftHand"), 0]
    el = a.jp[a.joints.index("LeftForeArm"), 0]
    bands = {
        "shoulder": (x > 0.10) & (x < el - 0.13) & (y > h - 0.23) & (y < h + 0.10),
        "elbow": abs(x - el) < 0.13,
        "wrist": abs(x - hand) < 0.085,
        "fingers": x >= hand + 0.085,
        "hip": (y > 0.73) & (y < 1.066),
        "knee": abs(y - 0.505) < 0.17,
        "ankle": y < 0.155,
        "torso": (y > 1.066) & (y < h - 0.23),
        "neck": (y > h - 0.01) & (y < h + 0.115) & (x < 0.10),
    }
    take = np.arange(len(e))[np.logical_or.reduce(list(bands.values()))][::6]
    bands = {k: np.flatnonzero(v[take]) for k, v in bands.items()}
    l, r = e[take].T
    lengths = lengths[take]
    f = a.f[np.isin(a.f, np.unique(e[take])).any(1)]
    v = np.unique(f)
    lut = np.empty(len(p), int)
    lut[v] = np.arange(len(v))
    f = lut[f]
    l, r = lut[l], lut[r]
    ix = a.first[v]
    bind = skin.vertex_normals(a.P[ix], f)
    idx = [i for i, k in enumerate(a.names) if k.startswith(("ArmPose", "Bend"))]
    delta, dn = [
        np.array([a.morph(a.names[k], attr)[ix] for k in idx]).astype(float).reshape(len(idx), -1)
        for attr in ("POSITION", "NORMAL")
    ]
    active = np.r_[np.arange(3, len(a.dance), 13), np.arange(len(a.dance) + 1, len(a.samples), 2)]
    ratio, deviation = [], []
    for m, w in zip(a.samples[active], a.coeffs[active][:, idx]):
        A, b = skin.skin_maps(a.J[ix], a.W[ix], m, a.D[ix])
        q = np.einsum("nij,nj->ni", A, a.P[ix] + (w @ delta).reshape(-1, 3)) + b
        ratio.append(np.linalg.norm(q[r] - q[l], axis=1) / lengths)
        normal = norm(np.einsum("nij,nj->ni", A, bind + (w @ dn).reshape(-1, 3)))
        surface = skin.vertex_normals(q, f)
        deviation.append(np.degrees(np.arccos(np.clip((normal * surface).sum(1), -1, 1)))[l])
    ratio, deviation = np.asarray(ratio), np.asarray(deviation)
    rows = {}
    print(a.who, len(active), "poses")
    for k, sel in bands.items():
        v = ratio[:, sel]
        dev = deviation[:, sel]
        rows[k] = {
            "samples": v.size,
            "stretch": int(np.sum(v > 2)),
            "pinch": int(np.sum(v < 0.35)),
            "peak": round(float(v.max()), 3),
            "normal95": round(float(np.percentile(dev, 95)), 2),
            "badNormals": int(np.sum(dev > 40)),
        }
        print(k, rows[k])
    if a.who == "ms-color":
        pr = a.ps[-1]
        uv = a.g.accessor(pr["attributes"]["TEXCOORD_0"])
        for val, other in [(0, a.ps[:3]), (1, a.g.gltf["meshes"][3]["primitives"])]:
            own = np.intersect1d(np.flatnonzero(uv[:, 1] == val), np.unique(a.g.accessor(pr["indices"])))

            def read(prs, key):
                return np.vstack(
                    [
                        a.g.accessor(p["attributes"][key])
                        if key in p["attributes"]
                        else np.zeros((len(a.g.accessor(p["attributes"]["POSITION"])), 1))
                        for p in prs
                    ]
                )

            # Mesh partitions may share one accessor. Only vertices used by the
            # adjacent surface belong in a seam comparison.
            used, start = [], 0
            for p in other:
                used.append(np.unique(a.g.accessor(p["indices"])).astype(int) + start)
                start += len(a.g.accessor(p["attributes"]["POSITION"]))
            used = np.concatenate(used)
            dist, ix = cKDTree(read(other, "POSITION")[used]).query(read([pr], "POSITION")[own])
            ix = used[ix]
            assert dist.max() < 1e-7
            error = {}
            for key in ("WEIGHTS_0", "JOINTS_0", "_DQS", "NORMAL"):
                error[key] = float(np.abs(read(other, key)[ix] - read([pr], key)[own]).max())
            print("neck", val, error)
    return rows


for tag in sys.argv[1:] or ["before", "after"]:
    rows = {who: check(Actor(WORK / tag / (who + ".glb"))) for who in ("mr-color", "ms-color")}
    (WORK / "test" / f"{tag}-regions.json").write_text(json.dumps(rows, indent=2))
