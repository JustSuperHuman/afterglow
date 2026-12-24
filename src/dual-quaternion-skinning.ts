import * as THREE from 'three';

const patched = new WeakSet<THREE.Material>();

// Dual-quaternion skinning blended with three's linear skin by the vertex attribute `_dqs` (glTF `_DQS`). Matches
// native Scene.hlsl and the corrective bake in scripts/prepare-color-dancers.py: positions and normals are mixed
// between the two skins, so the rebuilt shoulders keep their volume while elbows and hands stay linear.
const header = /* glsl */`
#ifdef USE_SKINNING
attribute float _dqs;
vec4 afgQuat(mat3 m) {
  float r00 = m[0][0], r11 = m[1][1], r22 = m[2][2], tr = r00 + r11 + r22; vec4 q;
  if (tr > 0.0) { float s = sqrt(tr + 1.0) * 2.0; q = vec4((m[1][2] - m[2][1]) / s, (m[2][0] - m[0][2]) / s, (m[0][1] - m[1][0]) / s, 0.25 * s); }
  else if (r00 > r11 && r00 > r22) { float s = sqrt(1.0 + r00 - r11 - r22) * 2.0; q = vec4(0.25 * s, (m[1][0] + m[0][1]) / s, (m[2][0] + m[0][2]) / s, (m[1][2] - m[2][1]) / s); }
  else if (r11 > r22) { float s = sqrt(1.0 + r11 - r00 - r22) * 2.0; q = vec4((m[1][0] + m[0][1]) / s, 0.25 * s, (m[2][1] + m[1][2]) / s, (m[2][0] - m[0][2]) / s); }
  else { float s = sqrt(1.0 + r22 - r00 - r11) * 2.0; q = vec4((m[2][0] + m[0][2]) / s, (m[2][1] + m[1][2]) / s, 0.25 * s, (m[0][1] - m[1][0]) / s); }
  return normalize(q);
}
vec4 afgMul(vec4 a, vec4 b) { return vec4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz)); }
vec3 afgRotate(vec4 q, vec3 v) { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }
void afgInfluence(mat4 bone, float weight, vec4 pivot, inout vec4 real, inout vec4 dual, inout float scale) {
  mat4 b = bindMatrixInverse * bone * bindMatrix;
  float s = length(b[0].xyz);
  vec4 r = afgQuat(mat3(b) / s); vec4 d = 0.5 * afgMul(vec4(b[3].xyz, 0.0), r);
  float w = dot(r, pivot) < 0.0 ? -weight : weight;
  real += r * w; dual += d * w; scale += s * weight;
}
#endif
`;

/** Patch every material of meshes that carry `_dqs`. Safe to call repeatedly. */
export function installDualQuaternionSkinning(root: THREE.Object3D) {
  root.traverse(node => {
    if (!(node instanceof THREE.SkinnedMesh) || !node.geometry.getAttribute('_dqs')) return;
    for (const material of Array.isArray(node.material) ? node.material : [node.material]) {
      if (patched.has(material)) continue;
      patched.add(material);
      const previous = material.onBeforeCompile.bind(material), key = material.customProgramCacheKey();
      material.onBeforeCompile = (shader: THREE.WebGLProgramParametersWithUniforms, renderer: THREE.WebGLRenderer) => {
        previous(shader, renderer);
        shader.vertexShader = shader.vertexShader
          .replace('#include <skinning_pars_vertex>', '#include <skinning_pars_vertex>\n' + header)
          .replace('#include <skinnormal_vertex>', `vec3 afgNormal = objectNormal;
#ifdef USE_TANGENT
vec3 afgTangent = objectTangent.xyz;
#endif
#include <skinnormal_vertex>
#ifdef USE_SKINNING
vec4 afgReal = vec4(0.0), afgDual = vec4(0.0); float afgScale = 0.0;
if (_dqs > 0.0) {
  vec4 afgPivot = afgQuat(mat3(bindMatrixInverse * boneMatX * bindMatrix) / length((bindMatrixInverse * boneMatX * bindMatrix)[0].xyz));
  afgInfluence(boneMatX, skinWeight.x, afgPivot, afgReal, afgDual, afgScale);
  afgInfluence(boneMatY, skinWeight.y, afgPivot, afgReal, afgDual, afgScale);
  afgInfluence(boneMatZ, skinWeight.z, afgPivot, afgReal, afgDual, afgScale);
  afgInfluence(boneMatW, skinWeight.w, afgPivot, afgReal, afgDual, afgScale);
  float afgLength = length(afgReal); afgReal /= afgLength; afgDual /= afgLength;
  objectNormal = mix(objectNormal, afgRotate(afgReal, afgNormal), _dqs);
  #ifdef USE_TANGENT
  objectTangent.xyz = mix(objectTangent.xyz, afgRotate(afgReal, afgTangent), _dqs);
  #endif
}
#endif`)
          .replace('#include <skinning_vertex>', `vec3 afgRest = transformed;
#include <skinning_vertex>
#ifdef USE_SKINNING
if (_dqs > 0.0) {
  vec3 afgMove = 2.0 * (afgReal.w * afgDual.xyz - afgDual.w * afgReal.xyz + cross(afgReal.xyz, afgDual.xyz));
  transformed = mix(transformed, afgRotate(afgReal, afgRest * afgScale) + afgMove, _dqs);
}
#endif`);
      };
      material.customProgramCacheKey = () => `${key}/afterglow-dual-quaternion-v1`;
      material.needsUpdate = true;
    }
  });
}
