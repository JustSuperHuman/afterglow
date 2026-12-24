"""Independently verify a Color .blend against its pristine runtime surface.

Run with Blender's Python, for example:
  blender -b --factory-startup --disable-autoexec --python-exit-code 1 \
    --python scripts/verify-color-surface-invariants.py -- \
    --candidate artifacts/color-side-repair/mr-color/final.blend \
    --source artifacts/color-reconstruction/pre-install/mr-color.glb \
    --output artifacts/color-side-repair/audit/invariants-final.json

This is read-only apart from the requested JSON report. Shape-key Basis data is
the geometry authority; mesh.vertices is checked separately as an export cache.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import bpy
import numpy as np


parser = argparse.ArgumentParser()
parser.add_argument("--candidate", type=Path, required=True)
parser.add_argument("--source", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
TOLERANCE = 1e-6  # one micrometre; accounts for equivalent float32 transforms


def canonical(value):
    return re.sub(r"[^a-z0-9]", "", re.sub(r"(?:\.\d{3})+$", "", value).lower())


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def coordinates(collection):
    result = np.empty((len(collection), 3), dtype=np.float32)
    collection.foreach_get("co", result.ravel())
    return result


def world_coordinates(local, matrix):
    transform = np.array(matrix, dtype=np.float64)
    return local.astype(np.float64) @ transform[:3, :3].T + transform[:3, 3]


def snapshot(obj):
    mesh = obj.data
    cache = coordinates(mesh.vertices)
    blocks = list(mesh.shape_keys.key_blocks) if mesh.shape_keys else []
    local_basis = coordinates(blocks[0].data) if blocks else cache.copy()
    basis = world_coordinates(local_basis, obj.matrix_world)
    shape_data = {
        key.name: world_coordinates(coordinates(key.data), obj.matrix_world) - basis
        for key in blocks[1:]
    }
    loop_indices = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", loop_indices)
    polygon_indices = np.empty(len(mesh.polygons), dtype=np.int32)
    loop_starts = np.empty(len(mesh.polygons), dtype=np.int32)
    loop_totals = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("material_index", polygon_indices)
    mesh.polygons.foreach_get("loop_start", loop_starts)
    mesh.polygons.foreach_get("loop_total", loop_totals)
    uv = None
    if mesh.uv_layers.active:
        uv = np.empty((len(mesh.uv_layers.active.data), 2), dtype=np.float32)
        mesh.uv_layers.active.data.foreach_get("uv", uv.ravel())
    materials = [material.name if material else "" for material in mesh.materials]
    vertex_materials = [set() for _ in mesh.vertices]
    for polygon in mesh.polygons:
        name = materials[polygon.material_index]
        for index in polygon.vertices:
            vertex_materials[index].add(name)
    rig = next((modifier.object for modifier in obj.modifiers if modifier.type == "ARMATURE" and modifier.object), None)
    bone_names = set(rig.data.bones.keys()) if rig else set()
    deform_groups = {group.index for group in obj.vertex_groups if group.name in bone_names}
    sums = np.zeros(len(mesh.vertices), dtype=np.float64)
    influence_counts = np.zeros(len(mesh.vertices), dtype=np.int32)
    minimum_weight = 1.0
    finite_weights = True
    for vertex in mesh.vertices:
        for group in vertex.groups:
            if group.group not in deform_groups:
                continue
            finite_weights = finite_weights and bool(np.isfinite(group.weight))
            minimum_weight = min(minimum_weight, group.weight)
            sums[vertex.index] += group.weight
            if group.weight > 1e-7:
                influence_counts[vertex.index] += 1
    return {
        "name": obj.name,
        "basis": basis,
        "cache": world_coordinates(cache, obj.matrix_world),
        "localBasis": local_basis,
        "shapes": shape_data,
        "shapeValues": {key.name: float(key.value) for key in blocks[1:]},
        "uv": uv,
        "loopIndices": loop_indices,
        "polygonMaterials": polygon_indices,
        "loopStarts": loop_starts,
        "loopTotals": loop_totals,
        "materialNames": materials,
        "vertexMaterials": vertex_materials,
        "bones": {bone.name: np.array(rig.matrix_world @ bone.head_local) for bone in rig.data.bones} if rig else {},
        "skin": {
            "vertices": len(sums),
            "maxNormalizationError": float(np.max(np.abs(sums - 1))) if len(sums) else 0,
            "unnormalizedVertices": int(np.count_nonzero(np.abs(sums - 1) > 1e-5)),
            "maxInfluences": int(influence_counts.max()) if len(sums) else 0,
            "moreThanFourInfluences": int(np.count_nonzero(influence_counts > 4)),
            "minimumWeight": float(minimum_weight),
            "finite": finite_weights,
        },
        "finite": bool(np.isfinite(basis).all() and np.isfinite(cache).all() and all(np.isfinite(value).all() for value in shape_data.values())),
    }


def skinned_meshes(objects):
    return [obj for obj in objects if obj.type == "MESH" and any(modifier.type == "ARMATURE" and modifier.object for modifier in obj.modifiers)]


def group_snapshots(objects):
    result = {}
    for obj in skinned_meshes(objects):
        name = canonical(obj.name)
        if name in result:
            raise RuntimeError(f"Ambiguous skinned mesh name: {name}")
        result[name] = snapshot(obj)
    return result


failures = []
report = {
    "candidate": str(args.candidate.resolve()),
    "source": str(args.source.resolve()),
    "coordinateAuthority": "Shape-key Basis, transformed to world metres",
    "toleranceMeters": TOLERANCE,
    "warnings": [],
}


def require(condition, message):
    if not bool(condition):
        failures.append(message)


try:
    bpy.ops.wm.open_mainfile(filepath=str(args.candidate.resolve()), load_ui=False, use_scripts=False)
    existing = set(bpy.context.scene.objects)
    candidate = group_snapshots(existing)
    bpy.ops.import_scene.gltf(filepath=str(args.source.resolve()))
    source_objects = [obj for obj in bpy.context.scene.objects if obj not in existing]
    source = group_snapshots(source_objects)
    current = candidate["body"]
    pristine = source["body"]
    same_count = len(current["basis"]) == len(pristine["basis"])
    report["vertexCount"] = {"candidate": len(current["basis"]), "source": len(pristine["basis"]), "equal": same_count}
    require(same_count, "Body vertex count changed; correspondence cannot be trusted")
    surface = {}
    for field in ["uv", "polygonMaterials", "loopIndices", "loopStarts", "loopTotals"]:
        a, b = current[field], pristine[field]
        equal = a is not None and b is not None and np.array_equal(a, b)
        surface[field] = {"candidateSHA256": digest(a) if a is not None else None, "sourceSHA256": digest(b) if b is not None else None, "exactlyEqual": bool(equal)}
        require(equal, f"Body {field} changed")
    report["surface"] = surface
    report["materialNames"] = {"candidate": current["materialNames"], "source": pristine["materialNames"]}

    cache_distance = np.linalg.norm(current["cache"] - current["basis"], axis=1)
    report["cacheMismatch"] = {"vertices": int(np.count_nonzero(cache_distance > TOLERANCE)), "maxDistanceMeters": float(cache_distance.max()), "basisUsedForAllChecks": True}
    if report["cacheMismatch"]["vertices"]:
        report["warnings"].append("Body mesh.vertices differs from Basis; all geometry checks use Basis. Synchronize the cache before export or review consumers that read mesh.vertices.")

    if same_count:
        p = pristine["basis"]
        displacement = np.linalg.norm(current["basis"] - p, axis=1)
        head = np.array([any("head" in name.lower() for name in names) for names in pristine["vertexMaterials"]])
        skin = np.array([any("mrcolor body" in name.lower() or "mrcolor arm" in name.lower() for name in names) for names in pristine["vertexMaterials"]])
        bones = pristine["bones"]
        wrists = [abs(value[0]) for name, value in bones.items() if canonical(name) in {"lefthand", "righthand"}]
        elbows = [abs(value[0]) for name, value in bones.items() if canonical(name) in {"leftforearm", "rightforearm"}]
        hand_threshold = min(wrists) - .045 if wrists else .70
        outer_limit = max(elbows) + .12 if elbows else .62
        allowed = skin & ~head & (np.abs(p[:, 0]) > .055) & (np.abs(p[:, 0]) < outer_limit) & (p[:, 2] > 1.10) & (p[:, 2] < 1.67)
        masks = {
            "faceAndHead": head,
            "handsAndWristCollars": np.abs(p[:, 0]) >= hand_threshold,
            "lowerBodyAndFeet": p[:, 2] < 1.0,
            "outsideArmAndFlankSupport": ~allowed,
        }
        region_report = {}
        for name, mask in masks.items():
            values = displacement[mask]
            maximum = float(values.max()) if len(values) else 0
            changed = int(np.count_nonzero(values > TOLERANCE))
            worst = np.flatnonzero(mask & (displacement > TOLERANCE))
            worst = worst[np.argsort(displacement[worst])[-8:]]
            region_report[name] = {"vertices": int(mask.sum()), "changedVertices": changed, "maxDistanceMeters": maximum,
                "worstVertices": [{"index": int(i), "source": p[i].tolist(), "candidate": current["basis"][i].tolist(), "materials": sorted(pristine["vertexMaterials"][i])} for i in worst]}
            require(changed == 0, f"Protected region moved: {name} ({changed} vertices, max {maximum:.9f}m)")
        edited = displacement > TOLERANCE
        report["protectedCoordinates"] = region_report
        report["geometryChanges"] = {
            "editedVertices": int(edited.sum()), "maxDistanceMeters": float(displacement.max()),
            "sourceBoundsOfChangedVertices": [p[edited].min(0).tolist(), p[edited].max(0).tolist()] if edited.any() else None,
        }
        facial = {}
        for name, original_delta in pristine["shapes"].items():
            value = current["shapes"].get(name)
            if value is None or value.shape != original_delta.shape:
                facial[name] = {"preserved": False, "missingOrWrongCount": True}
                require(False, f"Original facial shape missing or resized: {name}")
                continue
            difference = np.linalg.norm(value - original_delta, axis=1)
            maximum = float(difference.max())
            facial[name] = {"preserved": maximum <= TOLERANCE, "maxDeltaDifferenceMeters": maximum, "changedVertices": int(np.count_nonzero(difference > TOLERANCE))}
            require(maximum <= TOLERANCE, f"Original facial morph delta changed: {name} ({maximum:.9f}m)")
        report["originalFacialMorphs"] = facial

        correctives = {}
        for name, delta in current["shapes"].items():
            if name in pristine["shapes"]:
                continue
            q = current["basis"]
            support = skin & ~head & (np.abs(q[:, 0]) > .045) & (np.abs(q[:, 0]) < outer_limit) & (q[:, 2] > 1.18) & (q[:, 2] < 1.67)
            if name.lower().endswith("left"):
                support &= q[:, 0] > .045
            elif name.lower().endswith("right"):
                support &= q[:, 0] < -.045
            magnitude = np.linalg.norm(delta, axis=1)
            outside = magnitude[~support]
            outside_count = int(np.count_nonzero(outside > TOLERANCE))
            nonzero = magnitude > TOLERANCE
            correctives[name] = {
                "activeVertices": int(nonzero.sum()), "outsideSupportVertices": outside_count,
                "maxOutsideSupportMeters": float(outside.max()) if len(outside) else 0,
                "maxDisplacementMeters": float(magnitude.max()),
                "bounds": [q[nonzero].min(0).tolist(), q[nonzero].max(0).tolist()] if nonzero.any() else None,
                "worstOutsideVertices": [{"index": int(i), "position": q[i].tolist(), "delta": delta[i].tolist(), "materials": sorted(pristine["vertexMaterials"][i])}
                    for i in np.flatnonzero((~support) & nonzero)[np.argsort(magnitude[(~support) & nonzero])[-8:]]],
            }
            require(outside_count == 0, f"Corrective {name} moves vertices outside upper-body support")
        report["correctiveSupport"] = correctives

    accessories = {}
    for name, original_mesh in source.items():
        if name == "body":
            continue
        mesh = candidate.get(name)
        if mesh is None or mesh["basis"].shape != original_mesh["basis"].shape:
            accessories[name] = {"preserved": False, "missingOrWrongCount": True}
            require(False, f"Original skinned attachment missing or resized: {name}")
            continue
        difference = np.linalg.norm(mesh["basis"] - original_mesh["basis"], axis=1)
        maximum = float(difference.max()) if len(difference) else 0
        accessories[name] = {"preserved": maximum <= TOLERANCE, "vertices": len(difference), "maxDistanceMeters": maximum}
        require(maximum <= TOLERANCE, f"Original skinned attachment moved: {name}")
    report["attachments"] = accessories

    report["skinning"] = {name: mesh["skin"] for name, mesh in candidate.items()}
    report["finitePositions"] = {name: mesh["finite"] for name, mesh in candidate.items()}
    report["nonNeutralShapeDefaults"] = {name: {shape: value for shape, value in mesh["shapeValues"].items() if abs(value) > 1e-7} for name, mesh in candidate.items() if any(abs(value) > 1e-7 for value in mesh["shapeValues"].values())}
    for name, mesh in candidate.items():
        require(mesh["finite"], f"Non-finite coordinates in {name}")
        require(mesh["skin"]["finite"] and mesh["skin"]["minimumWeight"] >= 0, f"Invalid skin weights in {name}")
        require(mesh["skin"]["unnormalizedVertices"] == 0, f"Unnormalized skin weights in {name}")
        require(mesh["skin"]["moreThanFourInfluences"] == 0, f"More than four skin influences in {name}")
    require(not report["nonNeutralShapeDefaults"], "Non-neutral shape defaults remain in candidate")
except Exception as error:
    failures.append(f"Validator exception: {type(error).__name__}: {error}")

report["failures"] = failures
report["passed"] = not failures
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(report, indent=2))
print("COLOR_SURFACE_INVARIANTS", json.dumps({"passed": report["passed"], "output": str(args.output.resolve()), "failures": failures}), flush=True)
if failures:
    raise RuntimeError("; ".join(failures))
