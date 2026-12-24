import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

export async function createViewer(container, url) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setClearColor(0xe6e9df);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.3;
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(32, 1, .01, 1000);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = false;
  controls.enablePan = true;
  container.replaceChildren(renderer.domElement);
  let model, observer, disposed = false;
  const render = () => { if (!disposed) renderer.render(scene, camera); };
  const dispose = () => {
    if (disposed) return;
    disposed = true;
    observer?.disconnect();
    controls.dispose();
    scene.traverse(object => { object.geometry?.dispose(); for (const material of [].concat(object.material ?? [])) { for (const value of Object.values(material)) if (value?.isTexture) value.dispose(); material.dispose(); } });
    renderer.dispose(); renderer.forceContextLoss(); renderer.domElement.remove();
  };
  try {
    const gltf = await new GLTFLoader().loadAsync(url);
    model = gltf.scene;
    scene.add(model);
    model.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(model);
    const dimensions = box.getSize(new THREE.Vector3());
    const center = box.getCenter(new THREE.Vector3());
    if (![...dimensions, ...center].every(Number.isFinite) || dimensions.length() === 0) throw new Error('The model has no visible geometry');
    const height = dimensions.y;
    const radius = Math.max(height, dimensions.x, dimensions.z);
    model.position.sub(center);
    camera.position.set(radius * .07, height * .05, radius * 2.05);
    camera.near = radius / 1000; camera.far = radius * 100;
    controls.target.set(0, 0, 0);
    controls.minDistance = radius * .22; controls.maxDistance = radius * 8;
    controls.update();
    scene.add(new THREE.HemisphereLight(0xffffff, 0x727d62, 2.8));
    const key = new THREE.DirectionalLight(0xfff3df, 3.5); key.position.set(radius, radius * 1.4, radius * 2); scene.add(key);
    const fill = new THREE.DirectionalLight(0xdbe7ff, 2); fill.position.set(-radius, radius, -radius); scene.add(fill);
    const resize = () => { const width = Math.max(1, container.clientWidth), height = Math.max(1, container.clientHeight); renderer.setSize(width, height); camera.aspect = width / height; camera.updateProjectionMatrix(); render(); };
    observer = new ResizeObserver(resize); observer.observe(container);
    controls.addEventListener('change', render);
    resize();
    return { dispose, renderer, scene, camera, controls, model };
  } catch (error) { dispose(); throw error; }
}
