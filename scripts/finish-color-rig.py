"""Redistribute local influences and project skin stretch back onto the original pose controls.

Use ColorSamples (native check --color-samples) on the source files first. The bind mesh, UVs,
skeleton, key angles, expressions and topology stay fixed. Solve on welded vertices, then
broadcast to the material and UV splits. No change to controller conventions.
"""

import json
import sys

import numpy as np
from color_digit_weights import refine_digits
from color_finish import WORK, Actor, displacements, laplace, norm, put, skin, step
from scipy import sparse


def additional_keys(a):
    # A zero displacement key at 30 degrees absorbs the outward angle of the
    # chest-to-hip vector in neutral stance. No new driver type in either player.
    for s in ("Left", "Right"):
        for group, chain, knots in [
            ("Hip", ("Spine2", s + "UpLeg", s + "Leg"), (30, 67, 105, 137)),
            ("Wrist", (s + "ForeArm", s + "Hand", s + "HandMiddle1"), (38, 80)),
        ]:
            ctl = dict(zip(("from", "joint", "to"), [v.lower() for v in chain]))
            ctl["keys"] = []
            for angle in knots:
                name = f"Bend{s}{group}{angle}"
                a.names.append(name)
                a.mesh["weights"].append(0.0)
                ctl["keys"].append({"shape": name, "degrees": angle})
                for i, pr in enumerate(a.ps):
                    zero = np.zeros_like(a.P[a.slice(i)])
                    pr["targets"].append(
                        {
                            "POSITION": displacements(a.g, zero, True),
                            "NORMAL": displacements(a.g, zero, False),
                        }
                    )
            a.bend.append(ctl)
    a.extras["afterglow_bend_correctives"] = json.dumps(a.bend, separators=(",", ":"))


def regularize(a):
    # A little volume preservation at flexing joints, tapering away before rigid soles,
    # palms and the contact side of a tightly folded knee. Do not spread across islands.
    x, y, _z = a.p.T
    h = a.jp[a.joints.index("LeftArm"), 1]
    ax = abs(x)
    hand = a.jp[a.joints.index("LeftHand"), 0]
    knee = a.jp[a.joints.index("LeftLeg"), 1]
    hip = a.jp[a.joints.index("LeftUpLeg"), 1]

    def band(value, radius, feather):
        return step((radius - abs(value)) / feather)

    wrist = band(ax - hand, 0.102, 0.068)
    ankle = band(y - 0.071, 0.085, 0.058) * step((y - 0.018) / 0.035)
    pelvis = band(y - hip, 0.196, 0.123)
    patella = band(y - knee, 0.165, 0.103)
    mid = band(y - 1.125, 0.17, 0.09)
    neck = band(y - h - 0.054, 0.098, 0.055) * step((0.112 - ax) / 0.052)
    cuff = step((ax - 0.092) / 0.067) * step((0.38 - ax) / 0.08) * band(y - h, 0.182, 0.09)
    elbow = band(ax - a.jp[a.joints.index("LeftForeArm"), 0], 0.15, 0.08)
    digits = step((ax - hand - 0.025) / 0.05) * step((hand + 0.172 - ax) / 0.055)
    # Keep separate head boundary weights and nail attachments unchanged.
    cut = a.first >= a.offsets[4]
    neck *= step((h + 0.085 - y) / 0.04)
    blend = np.maximum.reduce(
        [
            wrist * 0.38,
            ankle * 0.39,
            pelvis * 0.52,
            patella * 0.26,
            mid * 0.3,
            neck * 0.15,
            cuff * 0.27,
            elbow * 0.32,
            digits * 0.12,
        ]
    )
    blend[cut] = 0
    adj = laplace(len(a.p), a.edges, 1 / np.maximum(a.length, 0.0006))
    ids = np.flatnonzero(blend > 0)
    sub = adj[ids]
    j = a.J[a.first]
    w = a.W[a.first]
    influence = sparse.csr_matrix(
        (w.ravel(), j.ravel(), np.arange(0, 4 * len(j) + 1, 4)), shape=(len(j), len(a.joints))
    )
    avg = (sub @ influence).toarray()
    # Adjust within existing skin support. A new joint may enter only in an empty
    # slot, to avoid dropping a fourth moving influence at a material border.
    w0 = influence[ids].toarray()
    trial = np.maximum(w0 + avg * blend[ids, None], 0)
    full = (w0 > 0).sum(1) >= 4
    trial[full] *= w0[full] > 0
    trial[(w0 == 0) & (trial < 0.0008)] = 0
    ji, wi = skin.top4(trial)
    wi[wi < 1.0e-6] = 0
    wi /= wi.sum(1, keepdims=True)
    ji[wi == 0] = 0
    j[ids], w[ids] = ji, wi
    d = a.D[a.first]
    # Prevent thinning on rotations while retaining the designed calf/thigh contact.
    d = np.maximum(
        d,
        np.maximum.reduce(
            [
                0.48 * wrist,
                0.32 * ankle,
                0.21 * pelvis,
                0.15 * mid,
                0.16 * patella,
                0.21 * digits,
                0.12 * neck,
            ]
        ),
    )
    d[cut] = a.D[a.first][cut]
    a.J, a.W, a.D = j[a.welded], w[a.welded], d[a.welded]
    for i, pr in enumerate(a.ps):
        if i == 4:
            continue
        sl = a.slice(i)
        for k, v in [("JOINTS_0", a.J), ("WEIGHTS_0", a.W), ("_DQS", a.D)]:
            attr = pr["attributes"]
            attr[k] = put(a.g, v[sl], a.g.gltf["accessors"][attr[k]]["componentType"])
    if a.who == "ms-color":
        # The neck bridge has two UV rings and shares vertices with a separate head.
        from scipy.spatial import cKDTree

        head = a.g.gltf["meshes"][3]["primitives"][0]
        vertices = a.g.accessor(head["attributes"]["POSITION"])
        valid = np.unique(a.g.accessor(head["indices"]))
        own = np.unique(a.g.accessor(a.ps[-1]["indices"])) + a.offsets[-2]
        gap, match = cKDTree(vertices[valid]).query(a.P[own])
        shared = gap < 1e-7
        normals = a.N[a.first].copy()
        normals[a.welded[own[shared]]] = a.g.accessor(head["attributes"]["NORMAL"])[valid[match[shared]]]
        for i in (0, 5):
            a.ps[i]["attributes"]["NORMAL"] = put(a.g, normals[a.welded[a.slice(i)]])


def samples(a, cols, bone, parent, count):
    # Farthest-point coverage of both pose coefficients and axial roll. Include both
    # loaded exercise poses and dances, so multiple reaches at one elevation contribute.
    q = a.samples[:, a.joints.index(bone), :3, :3]
    base = a.samples[:, a.joints.index(parent), :3, :3]
    rel = base.transpose(0, 2, 1) @ q
    weights = a.coeffs[:, cols]
    features = np.c_[weights, 0.46 * rel.reshape(len(q), -1)]
    keep = list(dict.fromkeys(weights.argmax(0)))
    dist = np.full(len(features), 1.0e5)
    for i in range(count):
        if i >= len(keep):
            keep.append(int(dist.argmax()))
        dist = np.minimum(dist, ((features - features[keep[i]]) ** 2).sum(1))
        dist[weights.max(1) < 0.14] = -1
        if dist.max() < 0.0009:
            break
    return np.asarray(keep)


def refit(a, side, group):
    x, y, _z = a.p.T
    u = x if side == "Left" else -x
    h = a.jp[a.joints.index(side + "Arm"), 1]
    e = abs(a.jp[a.joints.index(side + "ForeArm"), 0])
    k = a.jp[a.joints.index(side + "Leg"), 1]
    if group == "ArmPose":
        mask = (
            step((u - 0.074) / 0.056)
            * step((0.368 - u) / 0.075)
            * step((y - h + 0.228) / 0.095)
            * step((h + 0.092 - y) / 0.037)
        )
        bone, parent, limit, count = "Arm", "Shoulder", 0.013, 40
    elif group == "Elbow":
        mask = step((0.163 - abs(u - e)) / 0.057)
        bone, parent, limit, count = "ForeArm", "Arm", 0.007, 22
    elif group == "Hip":
        hip = a.jp[a.joints.index(side + "UpLeg"), 1]
        mask = step((0.242 - abs(y - hip)) / 0.089) * step((u + 0.026) / 0.064)
        bone, parent, limit, count = "UpLeg", "Spine2", 0.014, 27
    elif group == "Wrist":
        wrist = abs(a.jp[a.joints.index(side + "Hand"), 0])
        mask = step((0.084 - abs(u - wrist)) / 0.039)
        bone, parent, limit, count = "Hand", "ForeArm", 0.003, 20
    else:
        mask = step((0.213 - abs(y - k)) / 0.065) * step(u / 0.055)
        bone, parent, limit, count = "Leg", "UpLeg", 0.007, 23
    cols = [
        i
        for i, name in enumerate(a.names)
        if group in name and side in name and not name.endswith("Hip30")
    ]
    keys = [a.names[i] for i in cols]
    poses = samples(a, cols, side + bone, parent if parent == "Spine2" else side + parent, count)
    weights = a.coeffs[poses][:, cols]
    # Two rings of fixed boundary. Weld before fitting to avoid cracks.
    domain = mask > 0
    for _ in range(2):
        domain[np.unique(a.edges[domain[a.edges].any(1)])] = True
    region = np.flatnonzero(domain)
    inv = np.full(len(x), -1)
    inv[region] = np.arange(len(region))
    ix = a.first[region]
    edges = inv[a.edges[domain[a.edges].all(1)]]
    f = inv[a.f[domain[a.f].all(1)]]
    blend = mask[region, None]
    p = a.p[region]
    j, w, d = a.J[ix], a.W[ix], a.D[ix]
    maps = [skin.skin_maps(j, w, m, d) for m in a.samples[poses]]
    R, B = (np.stack(v) for v in zip(*maps))

    def apply(mat, vec):
        return np.einsum("bnij,bnj->bni", mat, vec)

    ri = np.linalg.pinv(R, rcond=0.16)

    # Include the tails of neighbouring keys in the solve, but refit only this joint.
    def combine(attr):
        out = np.zeros_like(B)
        for i, name in enumerate(a.names):
            if side not in name or not a.coeffs[poses, i].any():
                continue
            v = a.morph(name, attr)[ix]
            out += a.coeffs[poses, i, None, None] * v[None]
        return out

    q = apply(R, p[None] + combine("POSITION")) + B
    base = q.copy()
    l, r = edges.T
    rest = np.maximum(np.linalg.norm(p[l] - p[r], axis=1), 0.0006)
    op = laplace(len(p), edges, 1 / rest)

    def smooth(v):
        return (op @ v.transpose(1, 0, 2).reshape(len(p), -1)).reshape(len(p), -1, 3).transpose(1, 0, 2)

    lap = apply(R, (op @ p)[None])
    eop = sparse.csr_matrix(
        (np.r_[1 / rest, -1 / rest], (np.r_[l, r], np.tile(np.arange(len(l)), 2))),
        shape=(len(p), len(l)),
    )
    eop = sparse.diags(1 / np.maximum(np.asarray(abs(eop).sum(1)).ravel(), 1e-10)) @ eop

    # Damped fit per shape, independent sides. This is the projection back into the
    # subspace available to the runtime, including the overlapping reach controls.
    def solve(t, reg):
        return np.linalg.solve(weights.T @ weights + np.eye(len(keys)) * reg, weights.T) @ t.reshape(
            len(t), -1
        )

    def project(v):
        return (weights @ v.reshape(len(keys), -1)).reshape(q.shape)

    change = np.zeros((len(keys), len(p), 3))
    for it in range(24):
        diff = q[:, r] - q[:, l]
        ratio = np.linalg.norm(diff, axis=2) / rest
        if it in (0, 23):
            sel = ratio[:, (blend[l, 0] > 0.5) & (rest > 0.0015)]
            print(
                group,
                side,
                it,
                len(ix),
                "peak, p99, p01",
                np.round(np.percentile(sel, [100, 99, 1]), 3),
                "over 2",
                int((sel > 2).sum()),
                "below 0.35",
                int((sel < 0.35).sum()),
                flush=True,
            )
        # Relax stretched edges and resist compression, preserving real folds.
        compression = 0.72 if group == "Elbow" else 0.46
        pull = (
            np.clip(1 - 1.27 / np.maximum(ratio, 0.01), 0, 0.85)
            + np.clip(1 - 0.69 / np.maximum(ratio, 0.01), -0.85, 0) * compression
        )
        correction = (
            (eop @ (diff * pull[:, :, None]).transpose(1, 0, 2).reshape(len(l), -1))
            .reshape(len(p), -1, 3)
            .transpose(1, 0, 2)
        )
        move = (
            0.96 * correction
            + (0.13 if group == "Elbow" else 0.24) * (smooth(q) - lap)
            - 0.028 * (q - base)
        )
        delta = solve(apply(ri, move), 0.19).reshape(change.shape)
        change += delta * blend
        change *= np.minimum(
            1, limit * blend / np.maximum(np.linalg.norm(change, axis=2, keepdims=True), 1e-9)
        )
        q = base + apply(R, project(change))
    # Refit split normals to the actual deformed triangles rather than to the
    # unskinned morph. Preserve the small rest offset used for custom shading.
    n0 = skin.vertex_normals(p, f)
    wanted = np.stack([skin.vertex_normals(v, f) for v in q])
    target = norm(apply(ri, wanted)) - n0 - combine("NORMAL")
    correction = solve(target, 0.32).reshape(change.shape) * blend * 0.87
    for i, key in enumerate(keys):
        for attr, delta in [("POSITION", change[i]), ("NORMAL", correction[i])]:
            field = a.morph(key, attr)
            extra = np.zeros_like(a.p)
            extra[region] = delta
            eps = 1e-7 if attr == "POSITION" else 0.00015
            extra[np.linalg.norm(extra, axis=1) < eps] = 0
            extra = extra[a.welded]
            for m, pr in enumerate(a.ps):
                sl = a.slice(m)
                if extra[sl].any():
                    pr["targets"][cols[i]][attr] = displacements(
                        a.g, field[sl] + extra[sl], attr == "POSITION"
                    )


def main(who):
    print(who, flush=True)
    a = Actor(WORK / "before" / f"{who}.glb")
    additional_keys(a)
    a.weld()
    a.motions()
    assert max(np.max(np.abs(a.weights(m) - v)) for m, v in zip(a.dance, a.dance_weights)) < 0.001
    regularize(a)
    for side in ("Left", "Right"):
        for group in ("ArmPose", "Elbow", "Knee", "Hip", "Wrist"):
            refit(a, side, group)
    refine_digits(a)
    out = WORK / "rig"
    out.mkdir(exist_ok=True)
    print(a.g.save(out / f"{who}.glb"), flush=True)


if __name__ == "__main__":
    for who in sys.argv[1:] or ["mr-color", "ms-color"]:
        main(who)
