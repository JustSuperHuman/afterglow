# Asset sources

Git includes only `assets/public/models/chibi-dance.glb`, its preview, the TVBOO
demo, and shared animation data with source metadata. Other assets documented
below describe the optional local collection, which is ignored. See
[the asset layout](assets/README.md) for restoration and packaging behavior.

## Free franchise rigs (2026-09-22)

Samus, Mario and Hornet are installed in the 20-character local library after the user completed their free downloads. Creator checkout total: $0. Spider-Man costs $75 and was skipped under the free-only instruction; its discovery card identifies the price. Sources are direct creator listings, not torrents.

| Character | Creator source | Local runtime rig | Usage |
| --- | --- | --- | --- |
| Samus Aran / Metroid Dread | [Curiomatic](https://curiomatic.gumroad.com/l/DreadSamus) | 52 bones, 55 skinned meshes, embedded 4K armor textures | Fan recreation; creator terms and Nintendo character rights apply |
| Mario / Super Mario | [Arthur Shapiro](https://ashapiro.gumroad.com/l/fNOyt), model by Chris Nix | 284 bones, 19 skinned meshes, authored color textures; 2K normal / 1K surface maps | Included readme: personal work only, not commercial |
| Hornet / Hollow Knight: Silksong | [Krysidian](https://krysidian.gumroad.com/l/hornet) | 108 bones, 4 skinned meshes, baked cloak and authored eye silhouette | Credit Krysidian; underlying character rights and creator terms apply |

The original Downloads files remain unchanged. Extracted originals, texture files, and portable Blender derivatives are under `assets/reference/franchise-rigs/`. `sources.json` records archive hashes and members; `assets/reference/character-research/download-status.json` records acquisition and verification without receipt links or email addresses. No commercial or redistribution rights are inferred from free access.

`scripts/inspect-franchise-rig.py` audits the source skeletons, weighted meshes, geometry and textures with embedded Python execution disabled. All three have armatures, weighted meshes and no missing source textures. `scripts/prepare-franchise-rigs.py` maps body/finger joints, normalizes weights, bakes a neutral bind and exports `assets/public/models/{samus,mario,hornet}.glb`. Samus's cannon follows the forearm. Mario uses open eyes because the original lattice-controlled blink shells intersect the neutral portable face. Hornet retains its cloak silhouette with deformation joints; Blender procedural simulation and interactive controls are not exported. Full original controls remain in the source files.

`scripts/verify-franchise-rigs.mjs` checks every one of the current 50 shared motions on all three models: normalized nonzero skin weights, finite skeletons and sampled deformed vertices, ground contact, movement and repeatable seeking. Reports are in `artifacts/rigs/runtime-verification.json`; source audits and conversion reports are alongside it. Runtime thumbnails and rendered pose checks come from `scripts/verify-new-characters.mjs` with `AFTERGLOW_NEW_CHARACTERS=samus,mario,hornet`.

Creator-listing preview images in `assets/public/models/discover/` identify the sources locally. Their URLs are in `assets/reference/character-research/listings.json`. Installed gallery images are rendered from the local derivatives. Favorites store only character IDs in local browser storage; unfinished models remain on their own shelf.

The character, source motion, and reference recording are downloaded assets. The scene geometry, shaders, music analyzer, choreography scheduler, and UI are implemented in this project.

| Asset | Source | Notes |
| --- | --- | --- |
| Arissa | [Adobe Mixamo](https://www.mixamo.com/), downloaded from the [three.ws runtime character library](https://three.ws/character-library) | Rigged adult female character; `assets/public/models/arissa.glb`. Weapons hidden in the performance. Mixamo terms apply. SHA256 `768ee58c6cb1510d6d05871cdad75d724263bc56b90d58a2978f4e5b364fcf92`. |
| Michelle / SambaDance | [Three.js Michelle.glb](https://github.com/mrdoob/three.js/blob/8d81d9e1ca2442d9cd22b54e9bf5e36838a838e5/examples/models/gltf/Michelle.glb), Mixamo source | Two dance phrases are sampled from this mocap clip and retargeted to Arissa. SHA256 `7a87e15a99ccbc5e5877be66e1e4ecae0a581adcafa0cce1a5569f49909e968e`. |
| Hip-hop | [SimonDev character-controller example](https://github.com/SimonDevYoutube/ThreeJS_Tutorial_CharacterController/blob/b149e694e68791be0a11eff568cf9cafcb1b3e65/resources/zombie/hiphop.fbx) | Mixamo mocap. SHA256 `3047633184c384c053b19ead146d059d52efc384798706f8e3c5ddeeeeba85c60`. |
| Freestyle / Silly Dancing | [SimonDev example](https://github.com/SimonDevYoutube/ThreeJS_Tutorial_CharacterController/blob/b149e694e68791be0a11eff568cf9cafcb1b3e65/resources/dancer/Silly%20Dancing.fbx) | Mixamo mocap. SHA256 `41c0c68a019e149d1e8afb5f1b18458084e810ae3e5d66759f3cceb1b368eab5`. |
| Chibi idle | [Erina eka syaharani / syaharanichan on Sketchfab](https://sketchfab.com/3d-models/chibi-idle-38bb6fb5c29342ccb10be98f2289c769) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). User supplied the official GLB download. Original: `chibi-idle.glb`. Prepared version: `chibi-dance.glb`. Changes: 22 body joints named for retargeting, neutral bind pose, forward orientation, corrected pelvis pivot with attached clothing preserved, and a breathing clip. Original outfit and textures retained. Reproduce with `scripts/prepare-chibi.py` in Blender. Credit the creator and indicate these modifications when sharing. |
| Original reference | [TVBOO — Something 4 Ur Mind, WAKAAN](https://www.youtube.com/watch?v=0ociyIXY5cA) | Downloaded with yt-dlp for the requested local test. Video description credits visuals to XNK. This project does not own that recording or artwork. `assets/reference/` and local audio are git-ignored. |

The picker includes 12 Mixamo characters from the [three.ws runtime library](https://three.ws/api/avatars/library): Arissa, Eve by J. Gonzales, Medea by M. Arrebola, Claire, Lola by B. Styperek, Erika Archer, AJ, Amy, Megan, Remy, X Bot and Y Bot. Each includes its own skeleton; the shared dances are retargeted at selection time. The library identifies their asset license as Mixamo. Model files and thumbnails came from the URLs recorded in `assets/reference/avatar-library.json`; no claim of original authorship is made. These downloaded assets are for this local app; consult their original terms before redistributing a model collection.

The downloaded `samba.fbx` is an unused development candidate. Michelle remains the source of two dance phrases rather than a selectable performer.

Three requested Sketchfab listings are shown separately as **not dance-ready**: [Barefoot in white swimwear by restore50](https://sketchfab.com/3d-models/barefoot-in-white-swimwear-d79164660ad94396ba838147fd8328d9), [Helena by XRProfXR](https://sketchfab.com/3d-models/helena-afterglow-relaxed-spa-day-character-1ca0dc2c6273482980f2d5f1b8c5d356), and [A contortionist dancer by YØD](https://sketchfab.com/3d-models/a-contortionist-dancer-93aa0a1a22d446f0ab1488bdaa63324a). Their public metadata lists CC BY 4.0 and no animations. The supplied white-swimwear archive was inspected and contains an unrigged static scan; its mesh repair remains unfinished. Helena and the contortionist still require local files for rig inspection. Their listing thumbnails are credited in the picker.

SimonDev example repository license: MIT, Copyright (c) 2020 simondevyoutube. Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions: The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE. Third-party Mixamo assets retain their own terms.

## Expanded dance library

Sixteen additional Mixamo takes came from the [three.ws animation library](https://three.ws/api/animations/library): Arm Wave, Rib Pops, Raise the Roof, Running Man, Kick Step, Slide Step, Locking, Tutting, Body Wave, Snake, Robot, Bboy Uprock Indian Step, Soul Spin, Salsa, Rumba and Listening to Music. Together with the original four phrases, these supply 20 source motions. Exact download URLs, original labels and SHA256 hashes are recorded in `assets/public/motions/sources.json` and travel with the app as `dist/motions/sources.json`. The library clips are canonical-rig animation data; no additional character mesh is used at runtime. Mixamo asset terms apply.

The canonical bind skeleton was extracted from [three.ws cz.glb at commit 3be3894](https://github.com/nirholas/three.ws/blob/3be3894c7f80d1d572458a2fd7d17a9d68c14901/public/avatars/cz.glb) by `scripts/extract-motion-rig.mjs`. `assets/reference/motions/canonical-rig.json` contains only bone/ancestor transforms, allowing offline retargeting without a compressed mesh decoder. The local original and unused FBX motion candidates remain development references.

### Section-length dance takes

Twelve more complete Mixamo takes from the [three.ws animation library](https://three.ws/api/animations/library) bring the shared catalog to **32 motions**. `scripts/fetch-section-dances.mjs` pins the original take IDs and records URLs, durations and SHA256 hashes in `assets/reference/motions/sources.json` (also preserved in the runtime bundle metadata). These remain Mixamo assets under their original terms, bundled for offline local playback.

| Runtime label | Original take | Duration |
| --- | --- | --- |
| House party | House Dance Variation Two | 26.17 s |
| House shuffle | House Dance Variation 3 | 21.37 s |
| Charleston kicks | Dance Swing Charleston | 20.90 s |
| Shim Sham swing | Swing Dance Shim Sham Variation 1 | 24.70 s |
| Thriller groove | Thriller Dance Part 2 | 18.83 s |
| Thriller strut | Thriller Dance Part 3 | 25.57 s |
| Thriller finale | Thriller Dance Part 4 | 37.07 s |
| K-pop party | The Popular K-Pop Dance | 12.37 s |
| Shopping cart | Shopping Cart Silly Dance | 15.93 s |
| Hip-hop arm combo | Hip Hop Dancing With Arms | 21.97 s |
| Afoxe samba-reggae | Afoxe Samba Reggae Dance | 19.80 s |
| Slide & glide combo | Slide Hip Hop Dance Variation One | 17.30 s |

The director assigns intact full-body takes to 16–64-count groove/drop spans, preferring a complete take where space permits. Shorter sections and half-speed playback may use a continuous excerpt. No upper-body replacement or per-count syncopation is applied to these routines. Eight-count answer gaps, section changes and anticipation/impact windows remain available for the original short moves. `scripts/verify-section-routines.mjs` checks every new take on Debbie, Chibi and Leon, plus automatic choreography on all three demo recordings.

### Playful moves and martial accents

Eighteen additional Mixamo takes from the [three.ws animation library](https://three.ws/api/animations/library) bring the current shared catalog to **50 motions**. These are animation-only assets with the same canonical rig and original Mixamo terms. Exact source IDs, download URLs and SHA256 hashes are included in `assets/public/motions/sources.json`; `scripts/fetch-section-dances.mjs` reproduces the downloads and skips already verified local files.

| Runtime label | Original take | Duration |
| --- | --- | --- |
| Capoeira kick flow | Capoeira Kicks | 17.70 s |
| Capoeira ginga | Capoeira Idle | 3.43 s |
| Side kick | Side Kick | 2.00 s |
| Roundhouse kick | A Roundhouse Kick To The Side Of An Opponent | 2.50 s |
| Spinning back kick | Mma Spinning Back Kick | 2.03 s |
| Jab / cross | Boxing Jab Cross Combo | 2.10 s |
| Eight-punch combo | Eight Punch Combo | 2.97 s |
| Boxer bounce | Bouncing Boxing Idle | 2.20 s |
| YMCA | Doing The Ymca Dance | 4.50 s |
| Chicken dance | Doing The Chicken Dance | 4.77 s |
| Twist party | Doing The Twist Dance | 9.43 s |
| Shuffle groove | Doing The Shuffling Dance | 7.50 s |
| Crazy Legs | Swing Dance Charleston "Crazy Legs" | 2.47 s |
| African Rainbow | Female "African Rainbow" Dance | 7.33 s |
| Brooklyn uprock | Breakdance Brooklyn Style Uprocking | 4.87 s |
| Ballet flow | Ballet Dance Variation One | 12.37 s |
| Olodum samba | Samba Dance Olodum Variation Two | 18.20 s |
| Robot remix | Hip Hop Robot Dance Variation Two | 15.33 s |

The kicks supply the requested karate-style accents; their source labels identify generic kicks, MMA, boxing and capoeira rather than a karate kata. Cinematic and Street scores use martial accents on energetic counts, with eight counts between designated martial accents. Short strikes begin at the source's opening stance, complete whole cycles and retain their arms, legs and recovery. Flow and Club styles exclude martial moves. Capoeira kick flow is reserved for energetic drops. Twist, shuffle, African Rainbow, ballet, Olodum and Robot remix can occupy sustained 16–64-count sections. `scripts/preview-playful-martial.mjs` renders three poses each of representative kicks and party moves; the section verifier checks the full new clips on three rigs and their transitions on three demo songs.

## Debbie character

User-supplied `Debbie_Packed_44.blend` from `Downloads/V3_blender4.4Scene/V3_blender4.4Scene`. The user's source scene is preserved unchanged. This asset is not covered by the Sketchfab selections' CC BY attribution; its original license applies. The offline derivative is `assets/public/models/debbie.glb`, created by `scripts/prepare-debbie.py`.

Preparation retains all 136 authored deformation bones and skin weights, maps 52 body/finger joints, bakes a neutral T bind, embeds the supplied PBR textures, converts Blender hair/brow/lash transparency to glTF alpha masks, and adds 30 weighted hair bones. Seven visible mesh objects export as nine material primitives. A quiet breathing action is included. Blender control widgets, hidden alternate meshes and interactive constraints are omitted from the runtime GLB; the original scene retains them.

The white-swimwear scan repair is unfinished and is kept under `assets/reference/white-swimwear`; it is not a playable model.

## Grace and Leon

Both are user-supplied assets, available in the main character gallery and the second-dancer selector. No original authorship or new license is claimed. Source files in Downloads remain unchanged.

- **Grace:** `Grace+Ashcroft+UnPacked.blend` plus `textures.zip`. `assets/public/models/grace.glb` merges the body and hair deformation rigs, maps 52 canonical body/finger joints, retains the jacket/pants/boots outfit, and embeds the supplied textures. Complex Blender shader groups are converted to portable PBR materials. The derivative contains 216 bones; unused outfits, control widgets, constraints and particle systems are omitted.

Grace's left eye originally used a control-bone object parent. Preparation preserves its world transform while changing the parent to the merged armature object, keeping both skinned eyes in the export. Eye sockets use facial albedo rather than a normal map as color; eye shells retain transparency without writing depth or casting opaque shadows. Hair uses the original color/opacity textures, with the authored 5/3 diffuse UV scaling baked before glTF combines color and alpha. Hair, brows and lashes use cutout materials; strand color, roughness and highlights are tuned for the portable studio lighting. Close-ups and checks are generated by `scripts/render-face-detail.mjs final`.
- **Leon:** `glb.zip`, member `glb/Leon Suit.glb`, plus the original color textures in `Leon+blender.zip`. `assets/public/models/leon.glb` combines the matching suit/body/hair pieces into one 867-bone deformation rig with 52 canonical joints, preserving skin weights. Duplicate alternate outfits/hair and rig widgets are omitted. The original GLB's misplaced shader-mask color maps are replaced with the supplied skin, hair, shirt, suit, shoe and hand albedo maps. Game-specific packed normal/roughness inputs are replaced with portable material values. `scripts/convert-leon-textures.py` decodes the original DDS color maps without changing the source files.

`scripts/prepare-new-characters.py` reproduces the conversion using Blender with automatic Python execution disabled. Both models are rebound to neutral T poses and use the same 50 dance motions as other characters. Palm alignment uses wrist, middle-knuckle and index/pinky landmarks instead of imported hand-bone tails, preserving a straight neutral wrist and matching palm roll. Original textures are retained up to 4096 pixels; smaller sources are not upscaled. `scripts/inspect-hand-alignment.mjs --after` checks neutral wrists and animated wrist bend against every source motion. `scripts/verify-new-characters.mjs` checks moving, finite, grounded poses and renders gallery thumbnails; `scripts/verify-overlay-effects.mjs` checks Grace and Leon together in separate windows with soft, staggered explosions.

Debbie source SHA256: `63b7cfa4491ce01259baa585f8caafc2160326b4fbbcd4f009a737954f2c2929`.

Additional local demo: [Daddy Yankee — Gasolina (DJ XAN Remix), uploaded by DJXAN](https://www.youtube.com/watch?v=FNbh2mRdyUs). Downloaded at the user's request for local testing; `assets/public/audio/FNbh2mRdyUs.m4a`. The original reference remains selectable. Recording and remix rights remain with their respective owners.

Additional local demo: [Ian Asher — Take Me (To The Moon) (Official Audio)](https://www.youtube.com/watch?v=tNHXDNaNqsU), uploaded by Ian Asher. Downloaded at the user's request for local playback; `assets/public/audio/tNHXDNaNqsU.m4a`. Only the requested video is included, not the radio playlist. Recording rights remain with their respective owners.

## Spider-Man - Brand New Day (user supplied)

The user supplied `Spider-Man+Brand+New+Day.blend` and `Textures (1).zip`. This is a separate asset from the skipped paid Spider-Man (2004) listing. No purchase was made. Original files in Downloads remain unchanged; the extracted copy and archive hashes are in `assets/reference/franchise-rigs/spider-man-bnd/`.

The source has one 552-bone rig (143 marked for deformation). `scripts/prepare-franchise-rigs.py -- spider-man-bnd` creates a 116-bone runtime skeleton with 52 canonical body/finger joints, six visible source meshes (ten exported material primitives), and embedded tiled suit/accessory textures. Color maps retain their 4K resolution; normal maps use 2K and surface maps 1K. Shoes and raised webbing originally use Blender Surface Deform without vertex skin weights. Preparation samples the dense neutral suit's skin-weight field for these parts and normalizes the result. The complete original Blender controls remain in the source file.

The source references an unavailable displacement image on the hidden underlying body; the visible suit and all its supplied texture tiles are present. The runtime uses the visible suit, lenses, frames, shoes, webbing and webshooters and does not depend on that hidden body's displacement. Original asset terms and underlying character rights apply; no new license is asserted.

`artifacts/rigs/spider-man-bnd-source.json` records the source audit, `spider-man-bnd-preparation.json` records conversion, and `spider-man-bnd-runtime.json` records successful checks across all 50 shared motions: normalized nonzero weights, finite moving skeletons and sampled deformed vertices, grounded feet and deterministic seeking. Rendered pose checks are in `artifacts/new-characters/spider-man-bnd-*.png`; the installed model is `assets/public/models/spider-man-bnd.glb`.

## MP3s folder songs

Added at the user's request for local playback:

- [Star Monster — Crazy Brain](https://www.youtube.com/watch?v=6YTgbuWMmBo), uploaded by Star Monster: `assets/MP3s/Star Monster - Crazy Brain.mp3` (2:38). Source metadata: `assets/reference/6YTgbuWMmBo.info.json`.
- [Kesha — Blow (Cirkut Remix - Official Audio)](https://www.youtube.com/watch?v=52QwBdTDrcU), uploaded by kesha: `assets/MP3s/Kesha - Blow (Cirkut Remix).mp3` (4:05). Source metadata: `assets/reference/52QwBdTDrcU.info.json`. Only the requested video was added, not the radio playlist.

These are local MP3 derivatives of the supplied YouTube references. Original recording and remix rights remain with their respective owners. The writable folder is outside the application archive in portable builds.
