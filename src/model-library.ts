import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import type { Measured } from './choreographer';

/** Whatever dancers in the same character can share: retargeted takes, foot measurements, standing size. */
export type Wardrobe = { version?: number; clips?: THREE.AnimationClip[]; measures?: Map<number, Measured>; fit?: { scale: number; position: THREE.Vector3 } };
type Entry = { model: Promise<{ scene: THREE.Object3D; animations: THREE.AnimationClip[] }>; users: number; wardrobe: Wardrobe };

/**
 * One download, one set of geometry and textures per character file, however
 * many dancers wear it. Each dancer gets its own bones; the loaded original is
 * never posed. A file is freed when its last dancer leaves.
 */
export class ModelLibrary {
  private entries = new Map<string, Entry>();
  private instances = new WeakMap<THREE.Object3D, string>();

  async take(url: string) {
    let entry = this.entries.get(url);
    if (!entry) {
      const model = modelLoader().loadAsync(url).then(gltf => { separateMaterials(gltf.scene); return { scene: gltf.scene as THREE.Object3D, animations: gltf.animations }; });
      this.entries.set(url, entry = { model, users: 0, wardrobe: {} });
    }
    entry.users++;
    try {
      const { scene, animations } = await entry.model, copy = instance(scene);
      this.instances.set(copy, url);
      return { scene: copy, animations };
    } catch (error) { if (--entry.users <= 0 && this.entries.get(url) === entry) this.entries.delete(url); throw error; }
  }

  wardrobe(object: THREE.Object3D): Wardrobe { return this.entries.get(this.instances.get(object) ?? '')?.wardrobe ?? {}; }

  /** Let a dancer's model go. Imported models are not shared and are freed at once. */
  release(object: THREE.Object3D) {
    object.traverse(node => { if (node instanceof THREE.SkinnedMesh) node.skeleton.dispose(); });
    const url = this.instances.get(object);
    if (!url) { free(object); return; }
    this.instances.delete(object);
    const entry = this.entries.get(url);
    if (!entry || --entry.users > 0) return;
    this.entries.delete(url); void entry.model.then(({ scene }) => free(scene));
  }
}

/**
 * A glTF loader that decodes embedded textures straight from memory. The stock
 * one gives every image an object URL, and creating one waits on the browser
 * process: seconds of frozen window when a large character loads.
 */
export function modelLoader() {
  return new GLTFLoader().register(parser => {
    const stock = parser.loadImageSource.bind(parser), decoded = new Map<number, Promise<THREE.Texture>>();
    parser.loadImageSource = (index: number, loader: THREE.Loader) => {
      const image = parser.json.images[index];
      if (image.bufferView === undefined || !(loader as THREE.ImageBitmapLoader).isImageBitmapLoader) return stock(index, loader);
      const ready = decoded.get(index);
      if (ready) return ready.then(texture => texture.clone());
      const loading = parser.getDependency('bufferView', image.bufferView).then(async (bytes: ArrayBuffer) => {
        const texture = new THREE.Texture(await createImageBitmap(new Blob([bytes], { type: image.mimeType }), { premultiplyAlpha: 'none', colorSpaceConversion: 'none' }));
        texture.needsUpdate = true; Object.assign(texture.userData, image.extras, { mimeType: image.mimeType });
        return texture;
      });
      decoded.set(index, loading);
      return loading;
    };
    return { name: 'afterglow-direct-images' };
  });
}

function free(object: THREE.Object3D) {
  object.traverse(node => {
    if (!(node instanceof THREE.Mesh)) return;
    node.geometry.dispose();
    for (const material of Array.isArray(node.material) ? node.material : [node.material]) { for (const value of Object.values(material)) if (value instanceof THREE.Texture) value.dispose(); material.dispose(); }
  });
}

/** A second body for a loaded model: new nodes and bones, shared geometry and materials. */
function instance(source: THREE.Object3D) {
  const copy = source.clone(), twins = new Map<THREE.Object3D, THREE.Object3D>(), skeletons = new Map<THREE.Skeleton, THREE.Skeleton>();
  const pair = (a: THREE.Object3D, b: THREE.Object3D) => { twins.set(a, b); a.children.forEach((child, i) => pair(child, b.children[i])); };
  pair(source, copy);
  for (const [from, to] of twins) {
    if (!(from instanceof THREE.SkinnedMesh) || !(to instanceof THREE.SkinnedMesh)) continue;
    // Meshes that share a skeleton keep sharing one: its matrices upload once a frame.
    let skeleton = skeletons.get(from.skeleton);
    if (!skeleton) skeletons.set(from.skeleton, skeleton = new THREE.Skeleton(from.skeleton.bones.map(bone => (twins.get(bone) ?? bone) as THREE.Bone), from.skeleton.boneInverses.map(m => m.clone())));
    to.bind(skeleton, from.bindMatrix);
  }
  return copy;
}

/**
 * Give meshes that need different shaders (skinned or not, morphing, tangents)
 * their own copy of a shared material. Three.js otherwise switches the one
 * material between programs several times every frame.
 */
export function separateMaterials(root: THREE.Object3D) {
  const variants = new Map<THREE.Material, Map<string, THREE.Material>>();
  root.traverse(node => {
    if (!(node instanceof THREE.Mesh)) return;
    const g = node.geometry as THREE.BufferGeometry, shape = [node instanceof THREE.SkinnedMesh, ...['position', 'normal', 'color'].map(name => (g.morphAttributes as Record<string, unknown[]>)[name]?.length ?? 0), !!g.getAttribute('tangent'), g.getAttribute('color')?.itemSize ?? 0].join();
    const own = (material: THREE.Material) => {
      let kinds = variants.get(material); if (!kinds) variants.set(material, kinds = new Map([[shape, material]]));
      let kind = kinds.get(shape); if (!kind) kinds.set(shape, kind = material.clone());
      return kind;
    };
    node.material = Array.isArray(node.material) ? node.material.map(own) : own(node.material);
  });
}
