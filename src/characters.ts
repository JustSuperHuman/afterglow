import installedAssets from 'virtual:installed-assets';
export type Character = { id: string; name: string; style: string; file?: string; thumbnail?: string; source?: string; franchise?: string; url?: string; rights?: string };
export const characterCatalog: Character[] = [
  { id: 'debbie', name: 'Debbie', style: 'Articulated hands · flowing hair', file: 'debbie.glb', thumbnail: 'debbie.png', source: 'User-supplied Blender character · original rig' },
  { id: 'spider-man-bnd', name: 'Spider-Man', franchise: 'Marvel · Brand New Day', style: 'Textured suit · raised webbing · articulated hands', file: 'spider-man-bnd.glb', source: 'User-supplied Spider-Man Brand New Day Blender rig and textures', rights: 'Original asset terms apply. Character rights remain with their owners. The supplied source rig is preserved with its Blender controls.' },
  { id: 'samus', name: 'Samus Aran', franchise: 'Metroid Dread', style: '4K armor · articulated arm cannon', file: 'samus.glb', source: 'Curiomatic · free fan rig', url: 'https://curiomatic.gumroad.com/l/DreadSamus', rights: 'Fan recreation. Nintendo owns the character; creator terms apply. Commercial and redistribution rights have not been verified.' },
  { id: 'mario', name: 'Mario', franchise: 'Super Mario', style: 'Classic outfit · expressive body rig', file: 'mario.glb', source: 'Arthur Shapiro · model by Chris Nix', url: 'https://ashapiro.gumroad.com/l/fNOyt', rights: 'Creator readme: personal work only, not commercial. Nintendo owns the character. The original Blender file retains the full facial controls.' },
  { id: 'hornet', name: 'Hornet', franchise: 'Hollow Knight: Silksong', style: 'Sculpted mask · flowing cloak silhouette', file: 'hornet.glb', source: 'Krysidian · free fan rig', url: 'https://krysidian.gumroad.com/l/hornet', rights: 'Credit Krysidian. Underlying character rights remain with their owners; commercial and redistribution rights have not been verified. Procedural cloak controls remain in the original Blender file.' },
  { id: 'grace', name: 'Grace', style: 'Ashcroft · jacket and boots', file: 'grace.glb', thumbnail: 'grace.png', source: 'User-supplied Grace Ashcroft Blender scene and textures' },
  { id: 'leon', name: 'Leon', style: 'Suit · shared dance library', file: 'leon.glb', thumbnail: 'leon.png', source: 'User-supplied Leon Suit GLB archive' },
  { id: 'chibi-idle', name: 'Chibi idle', style: 'Anime · original sailor outfit', file: 'chibi-dance.glb', thumbnail: 'chibi-idle.jpg', source: 'Erina eka syaharani · CC BY 4.0' },
  { id: 'arissa', name: 'Arissa', style: 'Nocturne · hooded goth' },
  { id: 'eve-by-j-gonzales', name: 'Eve', style: 'Dark leather · cyberpunk' },
  { id: 'medea-by-m-arrebola', name: 'Medea', style: 'Corset · mechanical' },
  { id: 'claire', name: 'Claire', style: 'Stylized · rockabilly' },
  { id: 'lola-b-styperek', name: 'Lola', style: 'Stylized · streetwear' },
  { id: 'erika-archer', name: 'Erika', style: 'Fantasy · archer' },
  { id: 'aj', name: 'AJ', style: 'Sport · street dance' },
  { id: 'amy', name: 'Amy', style: 'Casual · urban' },
  { id: 'megan', name: 'Megan', style: 'Casual · denim' },
  { id: 'remy', name: 'Remy', style: 'Streetwear · performer' },
  { id: 'x-bot', name: 'X Bot', style: 'Chrome · android' },
  { id: 'y-bot', name: 'Y Bot', style: 'Minimal · android' },
];

export const characters = characterCatalog.filter(character => installedAssets.models.includes(character.file ?? `${character.id}.glb`));
export const defaultCharacter = characters.find(character => character.id === 'spider-man-bnd') ?? characters.find(character => character.id === 'chibi-idle') ?? characters[0];
const placeholder = 'data:image/svg+xml,' + encodeURIComponent('<svg xmlns="http://www.w3.org/2000/svg" width="320" height="400" viewBox="0 0 320 400"><rect width="320" height="400" fill="#171323"/><circle cx="160" cy="140" r="44" fill="#544367"/><path d="M70 310v-32a90 90 0 0 1 180 0v32" fill="#544367"/></svg>');
export const thumbnailUrl = (file: string) => installedAssets.images.includes(file) ? `./models/${file}` : placeholder;

// Creator-described rigs. These are discovery entries, never runtime models.
// Promote only after acquisition, conversion, and local animation verification.
export const franchiseSources = [
  { id: 'discover-samus', name: 'Samus Aran', franchise: 'Metroid Dread', author: 'Curiomatic', thumbnail: 'samus.png', url: 'https://curiomatic.gumroad.com/l/DreadSamus', format: 'Blender', rig: 'Textured animation rig', detail: 'A detailed fan recreation with 49,651 triangles and 4K textures. A strong candidate for the cinematic stage.', preparation: 'Export a skinned GLB, map the body joints, and check armor deformation with the shared dances.', features: ['4K textures', '49.7k triangles', 'Body rig'], rights: 'Unofficial fan recreation. Nintendo owns the character; creator terms apply. No commercial or redistribution rights verified.', checked: '2026-09-22' },
  { id: 'discover-spider-man', name: 'Spider-Man', franchise: 'Marvel · Spider-Man (2004)', author: 'low_res_jpg', thumbnail: 'spider-man.png', url: 'https://lowresjpg.gumroad.com/l/sm2004', format: 'Blender 3.0+ · $75', rig: 'IK / FK with corrective bones', detail: 'Paid rig — skipped because this library uses free downloads only. A recreation of the Raimi suit with a symbiote variant, customizable materials, and corrective bones for flexible poses.', preparation: 'Bake procedural suit materials, export deformation bones, and retarget the humanoid skeleton.', features: ['IK / FK limbs', 'Corrective bones', 'Two suit variants'], rights: 'Creator-published fan recreation. Marvel character rights remain with their owners; check the download terms before sharing or commercial use.', checked: '2026-09-22' },
  { id: 'discover-mario', name: 'Mario', franchise: 'Super Mario', author: 'ashapiro', thumbnail: 'mario.jpg', url: 'https://ashapiro.gumroad.com/l/fNOyt', format: 'Blender', rig: 'Full body and facial controls', detail: 'An expressive animation rig with adjustable limb bends, a full facial rig, two skins, and lattice controls.', preparation: 'Bake lattice deformation and export a neutral skinned GLB. Short limbs need a dedicated retargeting and foot-contact check.', features: ['Facial rig', 'Body mechanics', 'Two skins'], rights: 'Listed as a free creator rig. Nintendo owns the character; free access does not grant franchise or redistribution rights.', checked: '2026-09-22' },
  { id: 'discover-hornet', name: 'Hornet', franchise: 'Hollow Knight: Silksong', author: 'Krysidian', thumbnail: 'hornet.png', url: 'https://krysidian.gumroad.com/l/hornet', format: 'Blender', rig: 'Body, hands and procedural cloak', detail: 'An expressive stylized recreation with cloak controls, optional fingered hands, pose libraries, and multiple shading styles.', preparation: 'Bake the procedural cloak and stylized materials. The unusual proportions need custom retargeting before dance playback.', features: ['Cloak controls', 'Hand poses', 'Shading styles'], rights: 'Creator-published fan rig, listed at $0+. Credit Krysidian; check the included terms and underlying character rights.', checked: '2026-09-22' },
];

export const discoveredCharacters = franchiseSources.filter(entry => !characters.some(character => entry.id === `discover-${character.id}`));

// Requested assets remain visibly separate until their downloadable files and
// skeletons have been inspected. A Sketchfab listing is not a playable model.
export const requestedCharacters = [
  { id: 'white-swimwear', name: 'Barefoot in white swimwear', author: 'restore50', uid: 'd79164660ad94396ba838147fd8328d9', slug: 'barefoot-in-white-swimwear', status: 'Static scan · mesh repair unfinished' },
  { id: 'helena', name: 'Helena · spa day', author: 'XRProfXR', uid: '1ca0dc2c6273482980f2d5f1b8c5d356', slug: 'helena-afterglow-relaxed-spa-day-character', status: 'Rig not yet verified' },
  { id: 'contortionist', name: 'A contortionist dancer', author: 'YØD', uid: '93aa0a1a22d446f0ab1488bdaa63324a', slug: 'a-contortionist-dancer', status: 'Rig not yet verified' },
];
