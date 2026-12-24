"""Offline GLB utilities for the current (post designer-weld) Color pair. Units are metres."""

import json
from pathlib import Path

import color_skin as skin
import numpy as np
from color_glb import COMP, Glb
from scipy import sparse
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "artifacts/color-finish"


def norm(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def step(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def put(g, data, component=5126, bounds=False):
    data = np.ascontiguousarray(data, dtype=COMP[component]).reshape(len(data), -1)
    a = {
        "componentType": component,
        "count": len(data),
        "type": ["", "SCALAR", "VEC2", "VEC3", "VEC4"][data.shape[1]],
        "bufferView": g.add_view(data.tobytes()),
    }
    if bounds:
        a.update(min=data.min(0).tolist(), max=data.max(0).tolist())
    g.gltf["accessors"].append(a)
    return len(g.gltf["accessors"]) - 1


def displacements(g, data, bounds):
    v = np.asarray(data, "f")
    nz = np.flatnonzero(np.any(v != 0, axis=1))
    i = g.add_sparse(len(v), nz, v[nz])
    if bounds:
        g.gltf["accessors"][i].update(min=v.min(0).tolist(), max=v.max(0).tolist())
    return i


class Actor:
    def __init__(self, path):
        self.who = Path(path).stem
        self.g = g = Glb(path)
        gl = g.gltf
        node = next(n for n in gl["nodes"] if n.get("name") == "Body")
        self.extras = node["extras"]
        self.mesh = gl["meshes"][node["mesh"]]
        self.ps = self.mesh["primitives"]
        self.names = self.mesh["extras"]["targetNames"]
        sk = gl["skins"][node["skin"]]
        js = sk["joints"]
        self.joints = [gl["nodes"][i]["name"] for i in js]
        self.jp = np.linalg.inv(
            g.accessor(sk["inverseBindMatrices"]).astype(float).reshape(-1, 4, 4).transpose(0, 2, 1)
        )[:, :3, 3]
        parent = {c: i for i, n in enumerate(gl["nodes"]) for c in n.get("children", [])}
        self.parents = []
        for j in js:
            p = parent.get(j)
            while p is not None and p not in js:
                p = parent.get(p)
            self.parents.append(js.index(p) if p in js else -1)
        self.offsets = np.cumsum(
            [0] + [gl["accessors"][p["attributes"]["POSITION"]]["count"] for p in self.ps]
        )
        self.P = self.attr("POSITION").astype(float)
        self.J = self.attr("JOINTS_0")
        self.W = self.attr("WEIGHTS_0").astype(float)
        self.W /= self.W.sum(1, keepdims=True)
        self.D = self.attr("_DQS")[:, 0].astype(float)
        self.N = self.attr("NORMAL").astype(float)
        self.F = np.vstack(
            [
                g.accessor(pr["indices"]).reshape(-1, 3).astype(int) + start
                for pr, start in zip(self.ps, self.offsets)
            ]
        )
        self.arm, self.bend, self.reach = [
            json.loads(self.extras[f"afterglow_{v}_correctives"]) for v in ("arm", "bend", "reach")
        ]

    def attr(self, key):
        return np.vstack([self.g.accessor(p["attributes"][key]) for p in self.ps])

    def morph(self, key, a="POSITION"):
        k = self.names.index(key)
        return np.vstack([self.g.accessor(p["targets"][k][a]) for p in self.ps])

    def slice(self, i):
        return slice(self.offsets[i], self.offsets[i + 1])

    def weld(self):
        _, self.first, self.welded = np.unique(
            self.P.round(7), axis=0, return_index=True, return_inverse=True
        )
        self.welded = self.welded.ravel()
        self.f = self.welded[self.F]
        self.p = self.P[self.first]
        self.edges = np.unique(
            np.sort(np.vstack([self.f[:, [0, 1]], self.f[:, [1, 2]], self.f[:, [2, 0]]]), axis=1), axis=0
        )
        self.edges = self.edges[self.edges[:, 0] != self.edges[:, 1]]
        self.length = np.linalg.norm(self.p[self.edges[:, 0]] - self.p[self.edges[:, 1]], axis=1)

    def weights(self, mat):
        """Evaluate pose keys in the moving chest's frame, as in ArmPoseCorrectives."""
        chest = mat[self.joints.index("Spine2")]
        m = np.linalg.inv(chest) @ mat
        p = np.einsum("nij,nj->ni", m[:, :3, :3], self.jp) + m[:, :3, 3]
        ids = {j.lower(): i for i, j in enumerate(self.joints)}
        up = norm(self.jp[ids["neck"]] - self.jp[ids["spine1"]])
        w = {}
        for side in ("left", "right"):
            a, b = [ids[side + x] for x in ("arm", "forearm")]
            axis = norm(self.jp[b] - self.jp[a])
            out = norm(axis - up * (up @ axis))
            fwd = np.cross(out, up) * (1 if side == "left" else -1)
            direction = norm(p[b] - p[a])
            angle = np.degrees(np.arcsin(np.clip(direction @ up, -1, 1)) - np.arcsin(axis @ up))
            rows = self.arm[side]
            w.update(
                zip([r["shape"] for r in rows], skin.key_weights([r["elevation"] for r in rows], angle))
            )
            grid = self.reach[side]
            w.update(
                zip(
                    [r["shape"] for r in grid],
                    skin.reach_weights(
                        [(r["azimuth"], r["elevation"]) for r in grid], direction, up, out, fwd
                    ),
                )
            )
        for b in self.bend:
            a, j, c = [p[ids[b[k]]] for k in ("from", "joint", "to")]
            degrees = np.degrees(np.arccos(np.clip(norm(j - a) @ norm(c - j), -1, 1)))
            rows = b["keys"]
            w.update(
                zip([r["shape"] for r in rows], skin.key_weights([r["degrees"] for r in rows], degrees))
            )
        return np.array([w.get(n, 0.0) for n in self.names])

    def motions(self):
        base = WORK / "before" / f"{self.who}-samples"
        labels = json.loads(base.with_suffix(".json").read_text())
        original = len(labels["shapes"])
        assert self.joints == labels["joints"] and self.names[:original] == labels["shapes"]
        n = len(self.joints) * 16
        frames = np.fromfile(base.with_suffix(".bin"), "<f4").reshape(-1, n + original)
        self.dance = frames[:, :n].reshape(len(frames), -1, 4, 4).transpose(0, 1, 3, 2).astype(float)
        self.dance_weights = frames[:, n:].astype(float)
        if original < len(self.names):
            extra = np.array([self.weights(m)[original:] for m in self.dance])
            self.dance_weights = np.c_[self.dance_weights, extra]
        # Recover the current keys, including those added after the original motion capture.
        self.exercises = {}
        for f in sorted((ROOT / ".cache/mocap/audit").glob(self.who + "-*.json")):
            clip = f.stem[len(self.who) + 1 :]
            mats = np.stack(
                [
                    [np.reshape(row["joints"][j], (4, 4)).T for j in self.joints]
                    for row in json.loads(f.read_text())
                ]
            )
            mats[:, :, :3] /= np.cbrt(np.abs(np.linalg.det(mats[:, 0, :3, :3])))[:, None, None, None]
            self.exercises[clip] = mats
        self.samples = np.concatenate([self.dance, *self.exercises.values()])
        self.coeffs = np.vstack(
            [self.dance_weights, *[self.weights(m) for m in self.samples[len(self.dance) :]]]
        )

    def tween(self, a, b, t):
        """Slerp in parent space about the joint's own pivot, without shortening bones."""
        parents = np.asarray(self.parents)

        def local(m):
            v = np.linalg.inv(m[parents]) @ m
            v[parents < 0] = m[parents < 0]
            return v

        def heads(m):
            return np.einsum("nij,nj->ni", m[:, :3, :3], self.jp) + m[:, :3, 3]

        al, bl = local(a), local(b)
        x, y = [Rotation.from_matrix(m[:, :3, :3]) for m in (al, bl)]
        out = np.tile(np.eye(4), (len(self.jp), 1, 1))
        out[:, :3, :3] = (x * Rotation.from_rotvec((x.inv() * y).as_rotvec() * t)).as_matrix()
        out[:, :3, 3] = heads(al) * (1 - t) + heads(bl) * t - heads(out)
        for k, j in enumerate(parents):
            if j >= 0:
                assert k > j
                out[k] = out[j] @ out[k]
        return out


def laplace(n, edges, weights):
    adj = sparse.csr_matrix((weights, edges.T), shape=(n, n))
    adj = adj + adj.T
    return sparse.diags(1 / np.maximum(adj.sum(1).A1, 1e-10)) @ adj - sparse.eye(n)


if __name__ == "__main__":
    for who in ("mr-color", "ms-color"):
        a = Actor(WORK / "before" / f"{who}.glb")
        a.weld()
        a.motions()
        print(
            who,
            "vertices",
            len(a.P),
            "welded",
            len(a.p),
            "keys",
            len(a.names),
            "exercises",
            len(a.exercises),
        )
        print("motion residual", np.max(np.abs([a.weights(m) for m in a.dance] - a.dance_weights)))
        matched = a.first[a.welded]
        for field in ("N", "W", "J", "D"):
            v = getattr(a, field)
            print(field, np.sum(v != v[matched]), np.max(np.abs(v.astype(float) - v[matched])))
        for r in [0, 1, 3, 4, 5]:
            print(r, a.g.gltf["materials"][r]["pbrMetallicRoughness"])
        print("key maxima", dict(zip(a.names, np.round(a.coeffs.max(0), 2).tolist())))
