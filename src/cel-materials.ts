import * as THREE from 'three';

const prepared = new WeakSet<THREE.Material>();

/** Preserve an authored three-band finish independently of the stage's PBR lights. */
export function prepareCelMaterial(material: THREE.MeshStandardMaterial, lift: { value: number }) {
  if (!material.userData.afterglow_toon || prepared.has(material)) return;
  prepared.add(material);
  const previous = material.onBeforeCompile.bind(material), key = material.customProgramCacheKey();
  const unlit = material.userData.afterglow_cel_unlit === true;
  material.onBeforeCompile = (shader, renderer) => {
    previous(shader, renderer);
    shader.uniforms.afterglowCelLift = lift;
    shader.fragmentShader = 'uniform float afterglowCelLift;\n' + shader.fragmentShader;
    shader.fragmentShader = shader.fragmentShader.replace('#include <opaque_fragment>', `
      float celLight = dot(normal, normalize(vec3(0.25, 0.5, 1.0)));
      float celBand = ${unlit ? '1.0' : 'celLight < 0.05 ? 0.49 : (celLight < 0.52 ? 0.76 : 1.0)'};
      outgoingLight = diffuseColor.rgb * celBand * clamp(1.0 + afterglowCelLift * 0.22, 0.7, 1.5) + totalEmissiveRadiance;
      #include <opaque_fragment>`);
  };
  material.customProgramCacheKey = () => `${key}/afterglow-cel-v1/${unlit}`;
  material.needsUpdate = true;
}
