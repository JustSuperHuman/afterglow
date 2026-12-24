# Asset sources

Git includes only `assets/public/models/chibi-dance.glb`, its preview, the TVBOO
demo, and shared animation data with source metadata. Other assets documented
below describe the optional local collection, which is ignored. See
[the asset layout](assets/README.md) for restoration and packaging behavior.

## Claudia (2026-10-31)

**Claudia** (`claudia.glb`) follows the user's supplied orange-shirt dance video
and the character canon at [Claudia.gallery](https://claudia.gallery/claudia/).
Claudia is an open character by anabology; the site's
[usage page](https://claudia.gallery/use/) permits references and derivative
work. Anthropic's marks remain theirs. This is generated fan work, unaffiliated
with Anthropic.

The detailed Tripo H3.1 mesh retains 308,482 triangles, a level T-pose, and a
65-joint Mixamo skin with 30 articulated finger segments. The editable Blender
source has 400 fitted Rigify control/helper bones driving the skin. Its hand
IK, foot IK, and finger controls were checked after reopening the saved file.
Native Direct3D validation passed all 50 shared motions, normalized skinning,
independent fingers, repeatable seeking, and actual Studio loading.

The 19.0 MB runtime GLB embeds a preserved 4K color atlas, a 2K normalized
lossless normal map, and a 1K packed surface map. Texture payload is 49.4%
smaller, and estimated RGBA8 texture memory with mipmaps is 56.25% lower than
the 4K master. Facial lip-sync and a mouth interior are not included.
Sources, reference screenshots, JustRMBG cutouts, texture maps, Blender rig,
rebuild scripts, hashes and verification reports are in
[`assets/characters/claudia/`](assets/characters/claudia/README.md). The model
and thumbnail are also installed in the published native app's `Assets/`.

## JustGains cast (2026-09-27)

**Hugh G. Mass** (`hugh-g-mass.glb`) is copied unchanged from `J:/ads/AmazingAds/hugh-g-mass`: a 77-bone Mixamo skeleton in T-pose with his own `Idle` clip, which the stage uses as rest motion. He is built on a purchased superhero model and is a Spider-Man parody, so treat him as internal until those rights are cleared.

The **marshmallow crew** (Mal, Pinky, Toast, Minty, Lilac, Sky, Bitty) is procedural three.js in `J:/ads/AmazingAds/marshmallow-gym-3d/src/mallow` and has no skeleton. `scripts/prepare-marshmallows.py` rebuilds each one in Blender to the film's spec, with the same body, noodle limbs, mitten hands, sneakers and accessories. It bakes the brand ink face into the body texture, one expression per character, and binds everything to a 27-bone Mixamo-named T-pose skeleton. The limbs have no elbows or knees: upper and lower joints blend over a long span, so they bend like noodles. Output goes to `assets/public/models/marshmallow-*.glb`. Rebuild with `blender --background --factory-startup --python scripts/prepare-marshmallows.py [-- mal,pinky]`.

**Marshmallow mode** (`src/marshmallow.mjs`) sends the crew on and off stage in shifts, around the lead and any backups, with gags on later drops. `scripts/verify-marshmallow-mode.mjs` checks it in the app, and `tests/marshmallow.test.mjs` checks the staging.

## Group moves for marshmallow mode (2026-09-27)

`scripts/fetch-group-motions.mjs` downloads and converts a separate group-move bundle, `assets/public/motions/group.json.gz`. It is loaded only in marshmallow mode, so the main 50-dance library and its load time are unchanged. Originals, hashes and URLs are in `assets/reference/motions/group/sources.json`, and a runtime copy is in `motions/group-sources.json`.

- **31 team dances and 14 workout moves** are Adobe Mixamo takes from the [three.ws animation library](https://three.ws/api/animations/library), on the canonical Mixamo rig. They include the macarena, cabbage patch, twist, jazz square, Rockette kick line, salsa steps, northern soul spins, tutting, wave, locking, house and samba, plus jumping jacks, air squats, burpees, push-ups, kettlebell swings, curls, sit-ups and a snatch. Mixamo terms apply.
- **18 partner routines (36 captures)** come from the [CMU Graphics Lab Motion Capture Database](http://mocap.cs.cmu.edu/), in two-subject trials recorded together. They include four salsa couples (subjects 60/61), synchronized and alternating jumping jacks, alternating squats, two chicken-dance duets, ring around the rosey, a high-five, a low-five, arm in arm, hand in hand, a soldiers march, a zombie march, a synchronized walk and a two-person whip (subjects 18–23). The script reads CMU's ASF/AMC files directly. Unmapped joints (hip joints, upper neck, fingers) are folded into their nearest mapped ancestor, so no rotation is lost. Each partner's floor path is kept relative to the couple, and couples are turned to face the audience. CMU's terms allow any use but not resale of the raw data. Credit: *The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217.*

In marshmallow mode, **team routines** and **group workouts** gather the whole crew into a chorus line, and the lead and any backups join in. Workout reps land on the beat. **Partner routines** pair up whoever is on stage; each couple dances the two halves of one capture, in place. `tests/marshmallow.test.mjs` and `scripts/verify-marshmallow-mode.mjs` cover them.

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

## Dance styles

The 91 moves in `assets/public/motions/styles.json.gz` were made for this project. They are keyed in Blender by the scripts in `scripts/dances/`, with no motion capture and no downloaded animation. They move the canonical rig described below, whose bone layout comes from the source credited there. The studio's other nine styles dance the takes listed in the rest of this section, packed into `assets/public/motions/captured.bin.gz`; their sources and terms below apply to that file and to those styles' pictures in `assets/public/dances/`.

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

### Captured dances (2026-11-10)

Seven dances were measured from dance videos, bringing the shared catalog to **57 motions**. Each is 96 counts (48.32 s) on the canonical rig, with one clip count per beat at 120 BPM. `scripts/mocap/sources.json` lists the reference videos, `scripts/mocap/dances.json` the exact phrases each dance uses, and `assets/public/motions/sources.json` records both with hashes. The downloaded videos, captures and takes stay under ignored `assets/reference/`.

| Runtime label | Danced at | Measured from |
| --- | --- | --- |
| Cutting shapes | 130 BPM | [SOFÍA SOFÍA, Monday Freestyle](https://www.youtube.com/watch?v=q-SARJ2QkTQ): 64 counts, then 32 counts mirrored |
| Weekend shuffle | 122 BPM | [SOFÍA SOFÍA, Weekend Shuffle-Cutting Shapes](https://www.youtube.com/watch?v=KjkieDpLzMQ): 64 counts and a mirrored reprise of the opening 32 |
| Sunset shuffle | 128 BPM | [SOFÍA SOFÍA, Shuffle Dancing!](https://www.youtube.com/watch?v=xj2W6f1H85g) (64 counts) and [Like I Do](https://www.youtube.com/watch?v=VsI1tiJkJBE) (32 counts) |
| House footwork | 121 BPM | [Hiro Suzuki, footwork demo at Urban Dance Camp](https://www.youtube.com/watch?v=eBrJoZSAwGI): three stretches |
| Loft house | 125 BPM | [Reo, House Freestyle, Style Dance Industry](https://www.youtube.com/watch?v=cU4VZSGCiOw): two stretches and a mirrored reprise |
| Block party | 116 BPM | [Prosenjit Guy Kundu, 15 Old School Hip Hop Dance Steps With Names](https://www.youtube.com/watch?v=82L37zmXjU4): Running man through Bart Simpson (the dancer on the right), then a mirrored reprise |
| Shuffle classics | 120 BPM | [Zanouji, 47 Shuffle Dance Moves in 3 Minutes](https://www.youtube.com/watch?v=p2JrE6JICKk): twelve eight-count moves (T-step, running man, Spongebob, Charleston, criss cross, V-step and variations) |

Two more videos were captured and not used: [Emylee x The Shuffle Vault, 50 Shuffling and Cutting Shapes Dance Moves](https://www.youtube.com/watch?v=FdNs0tVMOoc) and [SOFÍA SOFÍA, Tutorial How to Shuffle](https://www.youtube.com/watch?v=E8ZA7ryscmU).

Body pose comes from [NLF](https://github.com/isarandi/nlf) (Neural Localizer Fields, Sárándi and Pons-Moll, NeurIPS 2024). Its model weights are released for noncommercial research use only, and the steps and choreography belong to the dancers. Treat these seven dances as local, noncommercial assets until both are cleared. Fingers are a fixed relaxed pose (SMPL has no fingers), horizontal travel is removed like every dance in the library, and the capture follows one camera view, so depth is the least certain axis.

Measured results: averaged over each clip, the hips reach their low point within 30 ms of where the source dancers place it, no sole sinks more than 4.3 cm before the stage's own grounding, joint smoothness matches the Mixamo takes (`scripts/mocap/roughness.mjs`), and the largest joint step at 120 Hz on Debbie and Chibi is 0.19 rad, below the existing Thriller takes (0.41 rad).

### Encore dances (2026-11-10)

Five more dances in other styles bring the shared catalog to **62 motions**. They are built the same way and are also 96 counts each.

| Runtime label | Danced at | Measured from |
| --- | --- | --- |
| Solo Charleston | 114 BPM | [Maria (JazzyFeet), 20s Charleston Dance "Black Bottom"](https://www.youtube.com/watch?v=GH79MhBHN5s): two 48-count stretches |
| Afro steps | 114 BPM | [Mubanga Studios, My Top 8 Afro Dance Moves/Steps](https://www.youtube.com/watch?v=Np4hUKc9amo): 80 counts of the dancer in the centre, then a mirrored reprise of the opening 16 |
| Disco floor | 130 BPM | [Disco Dance, Disco Inferno choreography](https://www.youtube.com/watch?v=r-q8cefnHZ8): 96 counts in one stretch |
| Funk locking | 115 BPM | [Michelle Oppenshaw, Locking Freestyle Solo (Locking4Life), filmed by Wesley Grainger](https://www.youtube.com/watch?v=KwTf99PptJQ): 80 counts, then 16 mirrored |
| Toprock | 120 BPM | [Simply Swagg Dance Studio, Toprock Choreography Volume 1](https://www.youtube.com/watch?v=P2bS_s55Xz4): two upright stretches (40 and 32 counts) and a mirrored reprise of the opening 24. The floor work between them is left out |

Five more videos were captured and not used: [JazzyFeet, 20s Charleston Dance "Charleston"](https://www.youtube.com/watch?v=bkPUC3gWvbE) (its old recording gives a weak beat grid), [Locking basics / steps & names](https://www.youtube.com/watch?v=TDNcTS6bjt4) and [Bimal Rana, 15 Basic Top Rock](https://www.youtube.com/watch?v=G6bndSwWBUg) (demonstrated at 96 and 90 BPM, below the 100 to 140 BPM a counted dance may have), [Toprock, 14 Variations](https://www.youtube.com/watch?v=g46heJKdY8U) (its shots are shorter than a phrase) and [SOFÍA SOFÍA, Shuffle/Cutting shapes freestyle](https://www.youtube.com/watch?v=bCq5WL2Lzps).

Charleston, disco and locking have no steady bounce, so `beatsync.py` places those takes by their landings (`"anchor": "landing"` in `scripts/mocap/sources.json`); afro steps and toprock use the bounce like the first set. Count one comes from where the steps change (`phrasing.py`), checked against the soundtrack.

The NLF terms and the dancers' ownership of their steps apply to these five exactly as above. The capture limits are the same too.

Measured results: the landing-placed dances have their limbs slowest 14 to 26 ms before the beat (target 20 ms), afro steps and toprock have their hips lowest 24 ms after it, no sole sinks more than 2.0 cm, and the largest joint step at 120 Hz on Debbie, Chibi and Leon is 0.27 rad (Funk locking), below the Thriller takes (0.41 rad).

### Exercise demo clips (2026-11-10)

`scripts/mocap/exercise-demo.mjs` uses five clips from the JustGains exercise library (`https://m.justgains.com/just-exercise-videos/v2/<name>.mp4`, listed in `J:/justgains/JustWatchOS/web-demo/src/data/exercises.seed.json`): `barbell-deadlift-grey-female`, `lunge-grey-female`, `dumbbell-front-squat-fullcolor-female`, `dumbbell-standing-overhead-press-grey-female` and `dumbbell-standing-lateral-raise-grey-female`. Three more are captured and unused: `barbell-bent-over-row-grey-female`, `dumbbell-hammer-curl-fullcolor-female` and `twist-squat-grey-female`. The downloads, captures and clips stay under ignored `assets/reference/`; nothing is added to the motion library. Body pose again comes from NLF, so its noncommercial research terms apply to anything made from these captures.

**Finger rig of the Color dancers.** Until 2026-11-10 every build of `mr-color.glb` and `ms-color.glb` had fingertips that bent the wrong way. The sculpts are sound (the last joint of each finger sits at the last crease, 21 to 31 mm from the tip, with its skin ahead of it); the fault was in `scripts/prepare-color-dancers.py`. It straightens the fingers for the dance bind by aiming each finger bone along the arm, and the last bone of a finger has no next knuckle to give it a direction: built from a matrix alone it pointed straight up, so aiming it folded the fingertip about 130 degrees up and back over the finger (its skin lay 21 mm behind and 21 mm above the joint). The export now points that bone at its own fingertip (`fingertip_directions`), measured from the skin the joint moves, and refuses to export a finger whose tip skin does not lie ahead of its joint. `node scripts/mocap/review-still.mjs --clip <any clip> --model mr-color --mode rest --fingers 0 --skin righthandindex3` prints where that skin lies (now 3 to 28 mm ahead). `repairFingers` in `scripts/mocap/exercise.ts`, which used to mend the loaded copy, finds nothing to do on these builds; it stays for rigs that do have the fault. Thumbs were never aimed and were never affected. The copies of both dancers in `F:\jteve` are older builds and still have the fault.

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

## Robin (user supplied)

The user supplied `ROBIN-TEEN-TITANS.rar`, containing a static Robin OBJ, an MTL file and four textures. The archive has no rig or usage terms. The original archive and extracted files are preserved under `assets/reference/robin/`; the archive SHA-256 is `76e2a8ecc40f04a9a4e097ab3bf84334d8ba52d4ec4a898c9e0dfd310b30cc1e`.

`scripts/prepare-robin.py` builds an editable Blender rig at `assets/reference/robin/robin-rigged.blend` and exports `assets/public/models/robin-teen-titans.glb`. The 59 joints include the shared dance skeleton, individual finger joints and seven cape controls. All four source meshes are skinned; the staff follows the left hand. The source UVs and textures are retained. Robin appears in both the Electron and native character catalogs when the local GLB is installed.

The runtime check in `artifacts/robin/runtime-verification.json` covers all 50 shared motions, skin weights, moving joints, finite poses, foot positions and repeatable seeks. `artifacts/new-characters/robin-teen-titans-*.png` contains stage captures. Model and character rights have not been verified for redistribution.

## MP3s folder songs

Added at the user's request for local playback:

- [Star Monster — Crazy Brain](https://www.youtube.com/watch?v=6YTgbuWMmBo), uploaded by Star Monster: `assets/MP3s/Star Monster - Crazy Brain.mp3` (2:38). Source metadata: `assets/reference/6YTgbuWMmBo.info.json`.
- [Kesha — Blow (Cirkut Remix - Official Audio)](https://www.youtube.com/watch?v=52QwBdTDrcU), uploaded by kesha: `assets/MP3s/Kesha - Blow (Cirkut Remix).mp3` (4:05). Source metadata: `assets/reference/52QwBdTDrcU.info.json`. Only the requested video was added, not the radio playlist.

These are local MP3 derivatives of the supplied YouTube references. Original recording and remix rights remain with their respective owners. The writable folder is outside the application archive in portable builds.

## Mr. Color and Ms. Color dancers

### Current dance models and editable rigs (2026-12-14)

The latest pair is in `assets/public/models/` with editable packed files in
`artifacts/color-polish/blender/`. The [review](assets/characters/exports/Color%20review/Review.md)
includes motion demos, material close-ups and measured limits. The older sculpt and
muscle-highlight sources remain in `assets/characters/`.

The starting point is the pair with November's designer changes. Their original
GLBs, Blender files, thumbnails and the original native libraries are in
`artifacts/color-finish/before/`. Keep those inputs intact. The shoulder pipeline
below predates this starting point.

1. Use the saved joint samples in `before/` with the exercise captures in
   `.cache/mocap/audit/`. The Release build of `Afterglow.Checks --color-samples <folder>`
   writes fresh samples beside the GLBs in a separate working folder when needed.
2. From the workspace root, run `python scripts/finish-color-rig.py` followed by
   `python scripts/finish-color-materials.py`. These write the intermediate rigs
   and the finished pair under `artifacts/color-finish/rig/` and `after/`. Run
   `python scripts/check-color-finish.py before after` for regional strain measurements.
3. Run `python scripts/color-demo-poses.py --checks` and `python scripts/export-color-review.py`.
   Use Blender 5.2 in background mode with `--disable-autoexec --python-exit-code 1`.
   For each model name (`mr-color`, `ms-color`), run `--python scripts/build-color-editable.py -- <name>`,
   then open the resulting `after/<name>.blend` in background mode with
   `--python scripts/verify-color-editable.py`.
4. Run `Afterglow.Checks --color-samples artifacts/color-finish/after` and
   `python scripts/verify-color-delivery.py`. Set `AFTERGLOW_CHECK_MODELS` to the absolute
   path of `after/` and `AFTERGLOW_CHECK_OUTPUT` to the test output directory for
   `Afterglow.Checks --color-dancers`. This native check also updates the live thumbnails.
5. For the demos, run `Afterglow.Checks --color-comparison artifacts/color-finish`
   and `node scripts/encode-color-demo.mjs`. For close-ups, run Blender with
   `--python scripts/render-color-details.py -- <name> <tag>` for each model and
   each tag (`before`, `after`), then `node scripts/color-detail-plates.mjs`.
   The local release hashes are in `artifacts/color-finish/installed.json`.

### Earlier build history

Mr. Color was restored to the October 7 dressed v2 at
`assets/characters/mr-color/model/mrcolor_v2_acc.blend`, before the subsequent
lat, armpit and arm-enlargement edits. Its evaluated upper-body geometry matches
both the earliest dressed v2 and the October 12 `pre-lats` backup, and it retains
the complete necklace rig. `artifacts/mr-color-history/rollback-audit.json`
records the comparison and original SHA-256 hashes. Source and posed clay
comparisons are under `artifacts/mr-color-history/`.

Ms. Color retains the October 15 `F:\Color-Models/ms-color/b/model/mscolor.blend`
source. `scripts/prepare-color-dancers.py` reads these
without modifying them and writes `assets/public/models/mr-color.glb` and
`ms-color.glb`. Preparation records source SHA-256 hashes under
`artifacts/color-dancers/`, resolves sculpt geometry, maps the CC4 body and finger
joints to the shared dance rig, normalizes skin weights, rebinds the arms outward
in a T pose, and embeds skin, tattoos, outfit, eye and hair-card textures.
Palm and knuckle landmarks establish a straight wrist and forward fingers;
CC4 elbow/knee share and forearm twist joints remain independently weighted.
Feet are aligned beneath the hips and turned forward. This preparation produces
the source for the shoulder reconstruction described below.
Blender-only particle strands and interactive muscle-highlight shaders are not
part of the dance export. Original supplied character and CC4 asset terms apply.

Mr. Color retains all 42 authored necklace links plus `Chain_Pendant`. The native
runtime simulates these rigid skin joints with a constrained rope and sculpt-fitted
collision spheres. Both characters pass all 50 shared dances, native render
readback, skin-weight, pause and seek checks.
The native foot-contact solver uses sampled skinned soles and fixed stance
anchors. Per-motion wrist/finger comparisons and 600-frame floor-contact
measurements are saved in `native/artifacts/color-dancers/*-anatomy.json`.

The initial November 1 reconstruction replaced the upper torso, shoulders and upper arms
with anatomy derived from corrected JustImagine front/back T-pose references and
Tripo 3.1 detailed meshes. The original faces, facial morphs, hands, lower bodies,
textures, skeletons and accessories are retained. The replacement is welded across
four closed neck/waist/forearm contours, with projected original UVs, new skin
weights, and locally smoothed influences that exclude unrelated leg joints.
Ms. Color's original separate head and body are joined before the neck cut so
their facial morphs survive on the continuous mesh. Neutral facial weights are zero.

The resumable generation scripts are `generate-color-tripo-donors.py` and
`generate-color-tripo-sculpt-donors.py`. The accepted sculpt output passes through
`inspect-color-reconstruction.py -- CHARACTER --sculpt`,
`graft-color-shoulders.py -- CHARACTER --sculpt`, `polish-color-graft.py -- CHARACTER`,
and `finalize-color-graft.py`; Blender scripts run headlessly with automatic
embedded Python disabled. Intermediate scenes, API task records, image references,
manifests and the pre-install backups are under `artifacts/color-reconstruction/`.
`Afterglow.Checks --color-dancers` additionally measures shoulder surface stretching
across all 50 motions, wrist/finger agreement, 600 frames of sole contact, and chain
physics. `--faces` verifies that blinks, smiles and eye motion reach the native GPU.

The raised-arm revision adds JustImagine front/back/right-side Y-pose references
and new Tripo 3.1 detailed geometry. `align-color-arms-up.py` aligns that donor;
`merge-color-arms-up.py` fits its three-dimensional arm cross sections into the
existing continuous skin, replaces diffuse shoulder/elbow weights with anatomical
transitions, and creates independent `ArmRaiseLeft`/`ArmRaiseRight` shoulder shapes.
Both native and Three.js renderers drive those shapes from arm elevation relative
to the moving chest. Original faces, hand geometry, feet, facial controls and the
necklace remain intact. `repair-color-arm-uvs.py` projects the original skin charts
by arm cross section, keeping one source chart per face; this avoids stretched
UV-island boundaries on the new shoulder surface. `smooth-color-arm-correctives.py`
bounds displacement gradients across neighboring skin vertices.

`generate-color-arms-up-donors.py` resumes saved Tripo tasks;
`finalize-color-arms-up.py` validates neutral morph defaults and records hashes.
References, task records, editable `final.blend` files, manifests and native review
captures are under `artifacts/color-arms-up-v2/`. The original source Blender files
are unchanged. `--color-dancers` now measures twelve arm cross sections over all
50 dances, requiring a minor/major ratio of at least 0.70 and retention of at least
85% of the bind-pose cross-section area. It also checks independent corrective
controls, torso-relative activation, clone isolation and deterministic resets.

Mr. Color's subsequent side repair replaces the UV-projected torso with the
original production mesh and its exact authored UVs, material slots and ink
charts. Only vertex positions, local weights and shoulder correctives are fitted
to the clean donor; no nearest-triangle UV transfer is used. The source albedo
also contained stretched flank strips and a Body/Arm color boundary. A welded
surface color solve reconstructs those skin regions from healthy neighbors,
adds periodic pore detail, reapplies the original separate tattoo layers, and
repairs the corresponding normal maps. Corrected atlas padding prevents UV-edge
and mipmap seams. Ms. Color keeps the preceding raised-arm revision.

The repair is reproduced by `align-color-arms-up.py --source` with the pristine
runtime, `merge-color-arms-up.py --preserve-original-surface`,
`fit-color-flank-surface.py`, `refit-color-pose-correctives.py`,
`harmonize-color-skin-seams.py`, and `apply-color-repaired-skin.py`. All geometry
solves read shape-key Basis coordinates; the final mesh cache is synchronized
before shading normals are rebuilt. `verify-color-surface-invariants.py` checks
exact UV/material/topology hashes, protected geometry, original facial deltas,
corrective support and skin weights. Neutral studio and unlit front/back/both-side
reviews are produced by `review-color-sides.py`; native `--color-surface LABEL`
captures those views in four poses. Sources, accepted atlases, editable final
scene, review captures and validation reports are in `artifacts/color-side-repair/`.

### Mr. Color v3: Dan's torso and shoulders (2026-11-02)

The installed `mr-color.glb` is built from `assets/characters/mr-color/model/mrcolor_v3_acc.blend`
(base: `mrcolor_v3.blend`). It replaces the raised-arm and side-repair revisions above for
Mr. Color; Ms. Color is unchanged.

Mr. Color's body is the reference character Dan's CC4 mesh (same 14,164-vertex cage, UVs
and skin weights, `shared/dan-ref/Dan.blend`). Two things had broken it. The cage had been
swung from Dan's 29° A pose down to 72° and then pulled onto the Tripo sculpt, which put
arm-weighted vertices on the lats and a fused web under each arm. Separately, CC4 puts the
upper arm's skin on its twist joints, and neither runtime drove them, so every arm roll spun
the whole deltoid.

v3 rests in Dan's authored A pose. On the torso, shoulders and upper arms the cage takes
Dan's layout, fitted to Mr. Color's longer arms, and the sculpt is carried onto it. The fit
is measured with the arms down, where the sculpt was made, and carried back through the skin.
Skin that touches the other body part with the arms down (the armpit and its front and back
folds) keeps Dan's own edge structure, inflated to meet the muscles. The head, face, hands,
forearms and legs keep their v2 geometry. Skin maps are resampled from the reviewed
side-repair skin through the same correspondence, so the flank fixes carry over. The tattoos are laid onto the new skin by
`apply-color-dan-tattoos.py`; "earned, not given." moved 3 cm toward the sternum so it stays on
chest skin.

Runtime deformation, identical in the native renderer and the Three.js stage:

- the shoulder girdle is skinned with dual quaternions (vertex attribute `_DQS`), the rest linearly;
- the shoulder-side upper-arm twist joint follows the arm's swing without its roll and the
  elbow-side one takes half the roll; Three.js now also drives CC4's elbow, knee and toe share
  joints and forearm twist joints, which native already did;
- weights across the armpit are smoothed; the upper arm itself stays rigid;
- `ArmPose{Left,Right}{A,Down}` correctives reproduce the A pose and the original arms-down
  sculpt exactly at their elevations (node extras `afterglow_arm_correctives`) and blend between them.

Reproduce with `python scripts/run-color-dan-pipeline.py [--from STEP] [--install]`
(rebuild, fit, textures, skin, tattoos, model, export). The v2 `.blend` files are read only.
Intermediates, reviews and check output are in `artifacts/mr-color-dan-rebuild/`; the v2
review renders are kept in `review-v2-backup/`.

Checks: `Afterglow.Checks --color-dancers` passes for both Color dancers. Mr. Color's results
on the 50 shared dances: shoulder edge stretch at most 4.14× (v2: 3.89×; p99 1.62× against
1.84×), arm cross-section roundness at least 0.756 and area retention at least 0.899, exact
corrective keys. `node scripts/verify-color-dan.mjs` checks the Three.js stage and
`node scripts/review-color-dan-web.mjs` renders shoulder close-ups there.
`ColorSkinning` (CPU skinning in the checks) now includes the dual-quaternion blend.

### Color shoulders v4: both dancers (2026-11-10)

The installed `mr-color.glb` and `ms-color.glb` come from `python scripts/run-color-shoulder-pipeline.py --install`.
It replaces every shoulder revision above for both dancers: the Tripo donors, the raised-arm shapes, the side
repair and Mr. Color v3. Those revisions each re-sculpted or re-laid the arms and left their own damage (ballooned
and sagging upper arms, a crease across the chest, pale flat panels where an arm lifts, torn armpit seams).

The cause they all worked around: both dancers were sculpted with the arms hanging and pressed to the body, on the
CC4 reference body's mesh (Dan). The armpit, the inside of the upper arm and the flank under it were one fused
crease in that sculpt, with guessed colour. Bound as it stood, lifting an arm dragged chest and lat into a web.

What the pipeline does, the same way for both:

- Sources are read only. Mr. Color: `assets/characters/mr-color/model/mrcolor_v2_acc.blend` (the October 7 sculpt,
  so his arms and tattoos are the original ones). Ms. Color: `F:/Color-Models/ms-color/b/model/mscolor.blend`
  (October 15). The reference is `shared/dan-ref/Dan.blend`, subdivided to the same vertices.
- Mr. Color's torso surface (not his arms) comes from his October 12-15 model in `F:/Color-Models`. The October 7
  sculpt draws the shoulder-blade and lat borders as thin saw-toothed fins that stand off the back and show as flaps
  in a dance; that later model had already corrected them. Earlier dance builds hid them by replacing the torso.
  The Body tile's colour and normal maps come from the same later model, since they were repainted for those lats.
- `measure-color-visibility.py` ray-casts the arms-down sculpt to find the skin it hides.
- `rebuild-color-shoulders.py` builds the T-pose bind. Visible skin is un-posed with the exact inverse of the
  runtime skin. Hidden skin takes the reference body's T-pose armpit, fitted as rigidly as possible at the dancer's
  local size and blended in by how hidden the skin was. The upper arm's cross-section, which the sculpt pressed flat
  on the inside, is completed from its visible skin. Skin weights are the reference body's authored CC4 weights.
- One corrective per arm (`ArmPoseLeftDown`, `ArmPoseRightDown`, node extras `afterglow_arm_correctives`) returns
  the rebuilt skin to the original sculpt as the arm comes down. The hanging arm is the sculpt to within
  floating-point error; the rebuilt skin appears as the arm lifts away from the body.
- `repair-color-hidden-skin.py` repaints the hidden skin in the Body and Arm tiles: the tone of the visible skin
  around it, carried across the mesh surface, with the reference body's pore detail and normal map. Mr. Color's
  ink is faded on that skin. Ms. Color's top is left as painted and its black is kept out of the skin.
- `prepare-color-dancers.py --shoulders` rests the rig in the T pose, bakes the correctives against the runtime
  skin and writes the dual-quaternion share per vertex (`_DQS`: 0.35 on the shoulder girdle, 0.9 on skin only the upper arm owns, 0.6 around the elbow).

Both renderers already drove the CC4 helper joints, `_DQS` and keyed correctives. Ms. Color no longer uses the
`ArmRaise` shapes.

Ms. Color's arms (same day, after review: "a little too bulky and a little twisted"):

- Slimmer, rounder upper arms. Her upper arm was an oval in section, about 10 x 12 cm at mid arm and 13 cm deep
  near the armpit after the inner-arm completion, so it read wide whenever the arm turned its broad side to the
  camera. `slim_arms` in `rebuild-color-shoulders.py` draws skin the arm owns toward the section's centre line,
  10% along each section's own long axis and 3% along the short one, fading out at shoulder and elbow; the
  inner-arm completion runs at 0.6 strength for her. Mid arm is now about 10.1 x 11.9 cm at the T pose (it was
  10.8 x 13.0). This is applied to the sculpt itself, so her hanging arm is slimmer by the same
  amount and the arms-down corrective still lands on it exactly.
- Even roll. CC4 skins the upper arm to two twist joints. With the runtime's default shares (shoulder end 0, elbow
  end 0.5 of the arm's roll) her biceps got about a fifth of a roll and the rest was wrung out over the last few
  centimetres above the elbow. A model can now set the two shares on its rig (`afterglow_upperarm_twist`, read by
  `src/cc4-deformation.ts` and native `Cc4Deformation.cs`); hers are 0.2 and 0.9, which with CC4's weights turns
  the skin in proportion to its distance from the shoulder. (Superseded the same day: both dancers now use 0.35 and 1, see the second pass below.)

Second pass (same day, after the exercise demo: "his neck is too bulky, especially near the traps", "his lats may be too big since things feel so stretched", and a press whose raised shoulders ballooned):

- Mr. Color's neck and trapezius. The trapezius climbed the neck as a ridged pyramid to the base of the skull.
  `slim_neck` draws skin toward the neck's own axis: 28% where the trapezius climbs the neck, 8% on the neck above
  it, nothing at the collarbones, shoulders, head and jaw, and irons the serrated crest. Half-width at the neck
  joint goes from 11.8 to 10.2 cm. The necklace is carried with the skin under each link at export
  (`carry_necklace`), so it still lies on him; the native rope and its clearance check pass unchanged.
- Mr. Color's lats. They stood 1.5 cm a side wider than the reference body's. `trim_lats` brings the flank in by up
  to 18 mm between waist and armpit (widest half-width 20.8 to 19.1 cm), which shortens what has to stretch when
  an arm goes up.
- Raised-arm correctives, both dancers. Above the T pose skinning alone carried lat, armpit and deltoid up as one
  lobe that stood out beside the chest. `raised_correctives` adds three keys per arm (`ArmPose<Side>Up35`, `Up60`,
  `Up80`, at about 35, 60 and 74 degrees of elevation), each posed with the collar lift measured in the captured
  overhead press (21, 26 and 28 degrees) and solved against the runtime skin: the shoulder's large forms are evened
  out and the bind's own relief laid back on top. `keyWeights` (`src/arm-pose-correctives.ts`, native
  `ArmPoseCorrectives.KeyWeights`) now blends keys on both sides of the bind pose. Across the 62 dances the worst
  shoulder stretch on Mr. Color fell from 4.09x to 3.51x and edges stretched more than 2x from 144 to 89.
- Fingertips (see "Finger rig of the Color dancers" above): the export aimed the last finger bone wrongly.
- Arms that hinge like the capture rig. A clip turns a dancer's bones by the same amounts from the T pose as it turned
  the capture rig's, whose elbows fold straight forward there. Measured on the skin against the reference body, Mr.
  Color's arms sat turned 9 to 15 degrees inward about their own length in the bind and Ms. Color's upper arms 52 to
  57 degrees outward, so every clip bent their elbows that far off their own hinge (her arms read as twisted).
  `arm_roll` measures it and `t_skeleton` turns each arm about its axis in the bind by that much; the hanging arm still
  lands on the sculpt exactly, because the arms-down corrective is solved through the same turn.
- Roll shared evenly, both dancers. `afterglow_upperarm_twist` is now 0.35 and 1 for both: with CC4's weights that
  turns the skin almost in proportion to its distance from the shoulder (a fifth of the roll on the deltoid, half at mid
  arm, all of it at the elbow). The default (0, 0.5) left over half of the roll to the last fifth of the arm, which
  wrung the skin at the elbow into a diagonal crease.
- Raised shoulders keep their cap and lose their creases. In the raised keys the top of the deltoid, which sank a
  quarter to a third toward the bone, is restored to its bind radius about the arm, and along the seam where arm and
  torso skin meet (and in the armpit) valley floors are lifted along the surface normal to the evened surface around
  them. Nothing slides, so nothing folds.
- Deep bends (`scripts/color_bends.py`, called by `bend_correctives` in `prepare-color-dancers.py`; node extras
  `afterglow_bend_correctives`). Bent far enough a forearm meets the biceps and a calf the hamstring; skin alone lets
  one pass through the other, which showed as a pinched, swirled pit inside the fold. Keys per elbow and knee hold the
  shape in which the two sides meet wherever they overlap, and both runtimes blend them by the joint's bend. Reworked
  in the third pass below.
- Ms. Color's neck (`seat_neck`). Her head ends in a ragged skirt lying on top of her body mesh, whose own edge
  zigzags 4.5 cm up the neck: two skins on one surface, weighted to different joints. A smooth ring is drawn round the
  neck through the middle of the overlap; above it the head lies on top and the body 1.2 mm inside it, below it the
  body lies on top and the skirt 1.5 mm inside, the skirt follows the body's surface, and each takes the other's skin
  weights where they overlap.
- `python scripts/audit-color-poses.py --character mr-color` replays the review player's poses of every exercise clip
  on the model file and reports creased, stretched and squeezed skin by region. On the eight clips sharp creases are
  under 0.8% of any region's edges on Mr. Color and under 0.1% on Ms. Color.

Third pass (night of 2026-11-10/11: "fix all creases, all textures, and perfect the models"):

- Deep bends, measured instead of assumed (`scripts/color_bends.py`). The first version used the same keys for both
  dancers and reached 13 cm (elbow) and 24 cm (knee) from the joint. Measured, Ms. Color's calf is already 2.4 cm into
  her hamstring at 60 degrees and 13.7 cm at 135 (more than half of each limb's thickness), Mr. Color's forearm 3.3 cm
  into his biceps at 80 degrees and 10 cm at 130, and at the deepest bends the two sides lie along each other to wrist
  and ankle. At the bottom of her squat the calf came out through the thigh as a pale patch, with a lip of skin
  standing behind the knee. Now:
  - Keys are found per dancer and side (`keys`): the first key is the last angle at which nothing overlaps yet and
    stays empty; the deepest keys are 150 (elbow) and 155 (knee), with no two keys more than 30 degrees apart. As
    exported: Ms. Color's knees 45, 65, 85, 115, 135, 155 and elbows 80, 110, 130, 150; Mr. Color's left elbow 45, 60,
    80, 110, 130, 150, right elbow 60, 80, 110, 130, 150, knees 85, 115, 135, 155. The runtimes read the angles from
    the model, so nothing changed there.
  - The fold reaches as far as the limb is long. Skin from just short of the wrist or ankle on is not flesh that
    gives: the parent's flesh yields to it instead of meeting it halfway.
  - The strip of skin at the bottom of the fold is laid onto the meeting level. Plain skinning turns it over (its
    calf edge ends on the thigh's side); left alone, as before, it stood up as a ridge once the two sides were pressed
    apart, and showed at the side of the knee as that lip.
  - A flank beside the contact is carried along, fading over a few centimetres, so the pressed face ends in a round
    shoulder and not in a cliff. Flesh behind the pressed face moves less the deeper it lies, over a depth that grows
    with the push: skin never overtakes the skin behind it (which rolled the flank over), and the far side of the
    limb, bone under skin at the shin, stays where it is.
  - Measured on the rebuild, what is left of the overlap is 2 to 6 mm at every key of both dancers, except Mr.
    Color's elbows at 150 degrees (16 to 22 mm, where his wrist is at his shoulder).
  - The push is evened over the limb's skin before it is applied; the 5 mm cells the contact is found on otherwise
    show as ripples along the edge of a deep contact.
  A `color_bends.Joint` built from `rebuild.npz` gives the plain skin, the meeting shape and the remaining overlap at
  any angle in under a second, without an export.
- Normals of every shape, exact (`scripts/color_glb.py`, `color_skin.normal_offset`, `exact_morph_normals` in the
  export). Blender's exporter derives a shape's normals from the shape key. For these models that wrote, for every
  vertex of every shape, the difference between the mesh's authored normals and computed ones, so each active shape
  added that difference to the lighting of the whole body: with two or three correctives live the skin lit flat and
  pale, abdomen and arms lost their modelling, and it changed with the pose. On top of that a corrective's offsets
  are solved through skin maps that differ from vertex to vertex, so the bind pose plus those offsets is not a
  surface whose normals mean anything where the corrective matters most (armpit, elbow and knee folds). The export
  now replaces them after writing the file: for a corrective, the change of the true surface normal at the pose it
  was shaped for, carried back through each vertex's skin map; for a facial shape, simply how it turns the surface.
  Vertices a shape does not touch get nothing, stored sparsely. Mr. Color's file went from 273 to 171 MB and Ms. Color's from 222 to 152 MB (the models installed before this pass were 261 and 211 MB).
- Ms. Color's neck, shading (`seat_neck`). The band round the base of her neck was not paint: colour and roughness of
  head and body agree there to 1/255. The head's skirt lies on the body but kept its own normals, 11 degrees off the
  body's in the middle and 27 at worst. Where the skirt lies on the body it now takes the normals the body shades
  with, at the point of the body's surface under each skirt vertex. (The head is some ten times denser than the body
  there. Laid and lit by the body's nearest vertex, as a first try did, the skirt showed in patches the size of the
  body's faces: hard-edged glossy streaks.) A faint line is still visible at the ring in a close-up, where the two
  surfaces change places.
- Textures (`scripts/repair-color-hidden-skin.py`, rewritten, with `scripts/color_maps.py`; about 1.5 minutes a
  dancer; `--out`, `--skip seams,even,garments,ink`, `--fields`):
  - Garments (`GARMENTS`, `garment_outline`, `paint_garment`). Ms. Color's top and both dancers' shorts are redrawn
    from one smooth outline each, with roughness following it. Mr. Color's "smudged" waistband was the band itself,
    painted red-brown between skin and black, and his leg hems were frayed; the tick above Ms. Color's waistband and
    two paint dabs (kneecap, arm) are gone (`remove_specks`).
  - Mr. Color's armpits. The pale hard-edged panel beside the script was the seam between the Body and Arm tiles,
    which differed there in tone (up to 44/255) and in mottling. `seam_match` brings both sides together over 5 cm;
    the repainted patch is feathered and takes the surrounding tone, with grain from nearby sound skin
    (`mirror_fill`, `swatch_fill`) and the reference body's pores on a level normal map; `keep_ink` keeps the script
    whole and removes a stray fragment of the feather on the inner arm.
  - Shadows painted into the skin where a body part stood against another in the sculpt (inner thighs, groin, arm
    against flank; `contact`) and on the knees are evened, keeping pores and mottling. Knees: 0.8 for her, 0.5 for
    him, whose painted knee structure mostly stays.
  - New maps: `Body_rough`, `Leg_base_feet`, `Leg_rough_feet` (Mr. Color), `Leg_base`, `Leg_rough` (Ms. Color). Do
    not put `color.png`, `alpha.png` or `rough.png` of a head into `tex/`: the export looks for the head's image by
    its exact name and stops.
  - Two exports must not run at once: both write Mr. Color's ink intermediates to `artifacts/color-dancers`.

Review and checks:

- `python scripts/review-color-shoulders.py --character mr-color --close` renders the rebuilt body in clay through
  a numpy copy of the runtime skin (`scripts/color_skin.py`), in any arm pose; `--mark` tints the rebuilt skin.
- `node scripts/review-color-shoulders-web.mjs ms-color` renders dance frames in the Three.js stage and asserts
  that the helper joints, `_DQS` and the corrective are live; `sheet-color-shoulders-web.py` tiles them.
- `python scripts/verify-color-glb-skin.py mr-color` compares an exported GLB with its rebuild.
- `Afterglow.Checks --color-dancers` reads the corrective keys from the model. With `AFTERGLOW_CHECK_KEEP_GOING=1` a failed anatomy check is listed and the run carries on to the necklace, render and thumbnail before failing; Mr. Color still misses the foot-contact limit by 1.3 mm (13.3 mm against 12), as he did before these builds. The check now names the frame: 1.40 s into the show, a foot whose plant weight is 0.63 and falling, with the other already lifted. The arm cross-section check skips a station that lies within a bent elbow's contact (two limbs of half-thickness r meet out to r / tan(half the opening) from the joint, plus 4 cm of flesh that gives). It
  measures only skin the arm's joints own, skips a station that lies inside the shoulder, and allows an arm to be
  as flat as it was sculpted (the hanging arm presses against the body) but no flatter.

Intermediates, review renders and check output are in `artifacts/color-shoulders/`; the models installed before
this build are kept in `artifacts/color-shoulders/pre-install/`.

## Vixen reference reconstruction

`assets/public/models/vixen.glb` is an authored Blender reconstruction of the character in the user-supplied Club Vixen turntable video (100 frames at 500 × 500). The editable source, extracted frames, render studies and complete rig are in `F:\Vixen\Vixen_TPose_Rigged.blend` and its adjacent folders. It is a reference reconstruction; pixel equality with the original has not been established.

The 92-bone skeleton includes canonical humanoid body and finger joints, facial controls, hair, hood tips and IK controls. The hands were rebuilt with continuous manifold glove surfaces, corrected positions for all 30 finger joints, smooth anatomical weights and a palm-down rest pose matching the dance library. `Hand_Articulation_v2` demonstrates open, curled, pointing, spread and isolated finger poses in the Blender source. The native Blender file retains its three-band Eevee cel materials and packed textures. The GLB includes albedo maps and `afterglow_toon` material metadata, interpreted by both the Electron and native renderers. Iris detail and restrained knit textures were generated with JustImagine; the mint chest panel is authored to follow the supplied garment reference. The original character design remains the property of its creator; no new license for the design is asserted.

## Claudia petite and facial revision (2026-11-01)

The local **Claudia · Vote for Bro** portable model now includes slimmer adult
proportions, rebuilt anatomical hands, a photographic face atlas, softer black
hair shading and four real mouth expressions with oral anatomy. The portable
GLB has 593,479 triangles, a 65-joint skin and 40.50 MB on
disk. Its editable Blender rig has 400 control/helper
bones, reopened control checks and head properties for the mouth shapes.
Native verification passed all 50 shared motions and all five mouth states
from four angles. Sources, measurements, rights, texture budgets and exact
evidence are recorded in [the asset README](assets/characters/claudia-vote-for-bro/README.md).
Earlier portable and web size figures above refer to the preceding build.
