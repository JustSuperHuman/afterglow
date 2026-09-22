# Afterglow Studio

A local Windows music visualizer with a rigged 3D performer, motion-captured choreography, full-song lookahead, and layered GPU effects. Built with TypeScript, Three.js and Electron. The desktop app requests the high-performance GPU and Direct3D 11 through ANGLE; this is not a native C++ DX11 engine.

## Run

The repository includes one small performer (Chibi), one TVBOO demo song, and all
50 shared dances. Optional models, songs, Blender projects, and source downloads
live in the ignored parts of [`assets/`](assets/README.md). Installed files are
discovered during development/build, so a fresh clone has no missing-model or
missing-demo menu entries. Restore your optional assets at the documented paths
and rebuild to use the full local library. `npm ci` installs the locked dependencies.

Open **Characters** in the top bar or **Change performer** on the preview to browse the casting library. Search by name, franchise, creator, or style; favorite performers for quick access. **Ready to dance** shows the installed collection (20 models on the original workstation), including the free Samus, Mario and Hornet rigs, each verified against all 50 shared motions. **Franchise finds** retains the $75 Spider-Man listing, skipped under the free-only preference. The user-supplied Spider-Man Brand New Day rig is also installed and verified against all 50 motions. Installed details include creator credits and usage notes. **Needs preparation** keeps unfinished selections visible. See [asset sources](ASSETS.md) for attribution and status.

Creative controls are organized into **Look**, **Motion**, **Layers**, and **Output**. Arrow keys move between tabs. The studio and casting library adapt to narrow screens. `node scripts/verify-library.mjs
node scripts/verify-preferences.mjs` checks library interactions, persistent favorites, model switching, source links, and responsive layout using the production Electron app.

```powershell
npm install
npm start
```

`bun run start` also runs a fresh TypeScript check and Vite production build before opening Electron from this checkout. Both commands stop if the build fails. The launcher uses the new `dist/index.html` even if `AFTERGLOW_DEV_URL` was left in the environment; it never launches an older portable executable. `npm run desktop` remains the explicit build-skipping shortcut.

For browser development: `npm run dev`. For the already-built desktop app: `npm run desktop`. Make a portable Windows build with `npm run package`; open `release/Afterglow-win32-x64/Afterglow.exe`.

Load track imports the included TVBOO recording. To download it again, install yt-dlp and FFmpeg on PATH and run `npm run reference`, then rebuild. Import track accepts MP3, WAV, M4A, OGG and FLAC, up to 250 MB / 20 minutes. Audio is decoded in memory and analysis stays on the machine.

Space plays/pauses. F opens the immersive view. The waveform and section strips seek. BPM and beat offset can be corrected in Render & timing.

## Transparent desktop overlay

Click **Overlay** to keep the dance scene above other apps in a frameless, transparent window. The same song, playback position and choreography continue. Drag the toolbar grip to move it; drag any edge or corner to resize it. Choose **Dancer + effects** for transparent lights and particles, or **Dancer only** for the performer. The opaque world background and floor are removed in both options.

Click **Clean capture** to hide the dancer controls and pass mouse clicks through to the apps underneath. **Ctrl+Shift+O** restores the controls; the Afterglow system-tray icon also restores them and offers **Back to studio**. If another app owns the shortcut, the toolbar directs you to the tray icon. **Studio** or **Escape** returns to the original studio window. Resize and position the overlay before starting your screen recorder, then record your desktop/display. This mode is separate from the built-in WebM export.

**Controls** in Studio, **Floating controls** in either dancer toolbar, or the tray menu opens a separate movable, resizable transport panel. It provides song position, play/pause, restart, ±10-second skips, volume, loop, Clean capture and recovery. It stays interactive during clean capture and controls the single audio player that both dancers follow. Drag its title bar outside the recording region or to another monitor (a second monitor is preferred when first opened). The panel is visible in a display recording if left inside the recorded area. Closing it leaves playback and the dancers running; reopening restores its window position for the current session.

The dashed box controls the dancer’s size and position. Effects spill beyond it across the display without shrinking the character. All presets keep the same character framing. The extra transparent canvas passes clicks through outside the dancer box; Clean capture passes clicks through everywhere.

**Add second dancer** in the overlay toolbar opens a second transparent, always-on-top window. Choose its character from the second window's selector. Each window has independent drag, resize and effects controls. Both dancers follow the main player's song, play/pause, seeking, tempo and dance style; only the main player produces audio. **Clean capture** from either window hides controls and enables click-through on both; the shared shortcut or tray icon restores both. **Studio** hides the second window until you return to Overlay, preserving its character and position. **Remove second dancer** closes only that window. Record your desktop/display to capture both together; the built-in WebM export still captures the main scene.

Choose **Dancer + soft explosions** for small, low-brightness starbursts around the character. Continuous rings, stars, scenery and comets are hidden; bursts retain their musical cue timing. **Hand trails** has its own checkbox in each dancer’s toolbar, enabled by default in every preset including **Dancer only**. Switching presets preserves that choice. Trails follow the hands without enabling scenery, bloom or colored character lights in Dancer only mode. With two dancers, **Stagger explosions** delays the second dancer's effects by two beats; hand trails still follow each dancer’s current motion. Clean capture hides the controls while leaving enabled trails visible.

## How music directs movement

1. A worker analyzes the entire track at 11,025 Hz, computing FFT spectral flux, energy, bass, treble, waveform and 24 logarithmic frequency bands.
2. Autocorrelation proposes a tempo; a whole-track tempo/phase search refines it. Beat anchors move slightly toward nearby transients. This assumes a mostly stable underlying tempo; manual correction is available for ambiguous or half-time estimates.
   **Drops** are found as sustained arrivals. The detector scores every beat by how far loudness and bass rise above the 16 counts before it, looking past any fill or silent gap in between. It adds how much intensity was missing over the preceding 32 counts and any climb in the build. A drop must reach near the song's peak loudness and stay there. Re-entries after a one-bar fill inside an ongoing drop score near zero and are ignored. The arrival is placed where full level lands, preferring the bar's downbeat, and phrases are re-aligned so each drop starts its own phrase. Shift+click the waveform to add a drop, or Shift+click a marker to remove one. Corrections are saved per audio file, like a manual beat grid; manual markers are gold.
   **Builds** are measured before each drop, 8 to 32 counts depending on how long the drop's bass or level is held back. Each build records snare-roll speed per beat and any silent gap before the drop. Tension rises with elapsed build time, brightness and roll density, and never relaxes until the release. The dancer gathers and reaches, surges at double time over the last four counts, freezes exactly on the gap, then releases. During the build the body coils forward with shoulder and arm pops on the snare roll. The drop opens the chest and arms with a small hop. Lights pop with the roll, dim in the gap, and flash on the drop, and the studio camera shakes briefly (never in the overlay, never with a locked camera). The riser spans the whole measured build. The timeline shows builds along the top of the waveform.
   **Beat accents** follow detected kick (below 150 Hz) and snare/clap/hat (1.5–5 kHz) onsets rather than only the beat grid, so they land on syncopations and fills. Kicks add a knee bounce resolved through the foot IK, so planted feet stay on the floor.
   **Lead line.** A harmonic/percussive split finds mid-range harmonic content that moves in pitch and swells like syllables. Where it is strongest, choreography favors arm and flow moves with stronger upper-body layering, and syllable onsets tilt the head and chest. It cannot tell a sung vocal from an expressive synth lead, and it is not stem separation. The timeline shows these passages along the bottom of the waveform.
3. Phrase energy and upcoming drops drive six 16-count choreography motifs, combining two-, four- and eight-count movements: glide/isolate/release, call/answer/reprise, travel/double accent, wave/turn/resolve, lock/step/counterpoint and long-form flow. Family preferences, recent-move penalties, subtle syncopation and alternating facing directions provide variety. The director preserves its 16-beat buildup, suspension, impact and recovery arc. Quiet sections move in half-time; slow-BPM bass tracks use quicker subdivisions only during energetic sections.
4. Fifty mocap takes include arm and body waves, rib pops, locking, tutting, running man, kick/slide steps, uprock, soul turns, salsa, rumba, hip-hop and samba. Booty shake and Twerk pulse have been removed from the library and all automatic routines. The director compares entry/exit joint poses, angular speeds and foot contacts to choose the next move and its starting phase. Compatible footwork can carry a second upper-body phrase through a weighted joint mask.
   Twelve complete section routines add House, Charleston, Shim Sham swing, three Thriller takes, K-pop, Shopping Cart, hip-hop arms, Afoxe samba-reggae and a slide combination. The original takes last 12–37 seconds. The director reserves 16–64 counts for these full-body routines, prefers a complete take when it fits, and leaves eight counts for short answers between routines. Their arms and internal sequence stay intact. Upcoming buildup/impact windows and changes of musical section still take priority.
   Eighteen more playful and martial moves add capoeira, side/roundhouse/spinning kicks, boxing, YMCA, Chicken Dance, Twist, Shuffle, Crazy Legs, African Rainbow, Brooklyn uprock, ballet, Olodum samba and Robot remix. Cinematic and Street weave martial accents into energetic passages; Flow and Club keep to dancing. Strikes start in their opening stance, complete whole cycles and keep all body parts coordinated. Longer takes get section-length slots, while short party gestures answer the main routines.
   The song is organized into acts by drop. Signature moves are saved for later acts: uprock, raise the roof, soul turn, side and roundhouse kicks, Brooklyn uprock, Thriller strut, K-pop, Charleston, House shuffle, Olodum and African Rainbow debut at the second drop; the spinning back kick, eight-punch combo, Crazy Legs, Capoeira kick flow, Thriller finale and Robot remix are held for the third. Each newly available move is featured when its act opens, strongly so on the drop itself, and every earlier use of a move makes it less likely to be chosen again. Songs with one or two drops spread these tiers across the drops they have, and songs without drops unlock them by thirds. Finale acts also widen the alternating facing. The routine strip tooltips name each act, and drop segments are labeled `Drop N`.
5. Quintic transitions and loop seams blend continuously. Each transition keeps a stable quaternion rotation path through turns. A smooth beat clock hits detected transients without abrupt clock-speed changes. Small hips/spine/shoulder/head accents propagate with short delays for follow-through.
6. Contact-aware two-bone leg IK steadies supporting feet; ground correction preserves jumps. Every skeletal pose comes from the audio clock, including holds, blends and foot plants, so pausing and seeking reconstruct the same pose. This is heuristic contact correction, not a physics or cloth simulation.
7. A full-song visual score moves through six environments: Nebula sanctuary, Aurora curtains, Hyperspace, Neon cathedral, Solar eclipse and Prism garden. Background shaders crossfade by phrase; portal rings give way to curtains, a skyline, hexagonal gates and crystal formations. Buildups gather light before drops open the scene. Five timed effect families add light fans, 2,400-particle starbursts, floor echoes, comet cascades and risers, alongside the existing shockwaves and wrist trails. Effects follow transient-aligned beats with spacing around major impacts; quiet passages leave room to breathe. Their state is reconstructed from the audio clock when seeking, without accumulated emissions.

**Motion → Backup dancers** adds two backup performers at the third drop: choose **Same as lead** or any installed character. They load and are retargeted as soon as they are chosen, not at the drop, and they perform the lead's own plan. With **Stagger backups** (default), they follow the same two-beat step as Stagger explosions. The first backup enters and dances two beats behind the lead, and the second four beats behind, a canon that ripples across the stage. Without staggering, both enter on the drop in unison. They slide in from the wings to marks upstage left and right. Same as lead follows character changes. The setting is saved, and the second overlay dancer receives its own backups through the shared settings. Tracks with fewer than three detected drops have no backup entrance; the Motion tab says how many drops were detected. `node scripts/verify-buildups.mjs` loads a local song and checks detected drops, build arcs (surge and freeze before every drop), the SURGE/RELEASE states, exact seek reconstruction, Shift+click drop editing and the frame rate. Set `AFTERGLOW_BUILDUP_SONG` to test another file. For tuning, `node scripts/diagnose-drops.mjs` analyzes every song in `assets/public/audio` and `MP3s`, and `python scripts/plot-drops.py` (requires matplotlib) plots energy, bass, builds, lead line and drops to `artifacts/drops/`. `node scripts/verify-backups.mjs` checks the act tiers, preloading, the staggered and unison entrances, the canon against the lead's pose, grounding, chosen characters and removal. Screenshots and results are in `artifacts/backups/`.

Once the backups enter, occasional group phrases bring all three onto the same count. They smoothly catch up, dance together, and ease back into the stagger without reversing their animation clocks. During the last six seconds (or twelve beats for faster music), the crew closes ranks and the lead high-fives both backups, holding contact at the end. The meeting point adapts to each rig's arm reach. All cues use song time, so pause, seek, loop and export reconstruct the same choreography. A very late third drop skips phrases or a finale that would not have room to complete. The Motion tab reports group moves and the finale automatically; no extra setting is needed. The backup verifier also checks synchronized poses, seek recovery, frame-by-frame transitions, and palm contact with different character proportions.

Dance style selects Cinematic, Street / hip-hop, Fluid / lyrical or Club / footwork combinations. Club favors recorded footwork and Latin steps. Fluid / lyrical retains flowing movement. Flow controls transition duration, Combined moves controls upper/lower-body layering, and Joint beat accents controls musical emphasis. The narrow colored routine strip shows individual combinations and supports seeking; the live choreography card shows the current role and upcoming move.

World selects the automatic full-song journey or pins one of the six environments. Timed effects controls cue effects independently from overall energy and bloom; the live caption identifies the active effect or counts down to the next one. Reduced camera & background motion also reduces the speed, spread and brightness of new effects. Locked camera now holds its position through builds and drops. Existing scene-layer switches also control the new geometry, lights and particles. Balanced quality halves the new starburst particle count.

Nine palettes are available: Ultraviolet, Aurora, Inferno, Lagoon, Sunset, Candy, Citrus, Ember and Moonstone. Color changes defaults to Silk palette journey; Liquid spectrum provides a continuous hue sweep and Fixed palette keeps the chosen colors. All animated modes vary three coordinated color paths, including their relationships and saturation, while keeping perceived brightness steady. Color flow offers Glacial, Slow & smooth (default), and Flowing speeds. There are no bar-line holds or color cuts. Manual palette, mode and pace changes fade from the current rendered colors over 3.2 seconds, even when interrupted by another choice. Portals, backgrounds, particles, lights, halos and floor rings share the score. After an intentional control fade, pausing freezes colors; seeking restores their music-clock state. Reduced motion slows the score another fourfold. Perceptual interpolation uses [Oklab](https://bottosson.github.io/posts/oklab/) with chroma reduction at the display gamut boundary, implemented in `src/colors.mjs`.

Ultra quality is the default: real 2× supersampling even on a 100% scale display, up to 4× MSAA in the HDR effects buffers, 4096-pixel self-shadow maps, and maximum supported texture anisotropy. A neutral studio environment supplies material reflections without adding a visible background. High uses 1.5× with MSAA and 2048-pixel shadows; Balanced uses 1× without MSAA or shadows. Render targets are limited to 16 million pixels and the GPU's supported dimensions. Character-only capture disables bloom and animated colored lighting; soft-explosion mode also uses steady neutral character lighting.

The system arranges and combines existing mocap; it does not generate new human motion with a learned model or separate drum stems. Tempo and drop detection are estimates and can need manual correction for a particular track.

## Characters and motion

Choose character opens a thumbnail gallery with **20 playable models**, including Spider-Man (Brand New Day), Samus, Mario, Hornet, Grace, Leon, Debbie, the requested Chibi idle, Arissa, Eve, Medea, Claire, Lola, Erika, AJ, Amy, Megan, Remy, X Bot and Y Bot. Spider-Man (Brand New Day) is the default performer; later character selections are remembered. Debbie’s original Auto-Rig Pro deformation weights are preserved in a portable skeleton: 136 authored deformation bones plus 30 added hair bones, with 52 body/finger joints mapped to the motion library. Her packed skin, clothing, eye and hair textures are embedded; hair, eyebrow and eyelash alpha masks remain visible offline. Ten three-bone hair chains use deterministic delayed head motion for soft follow-through. The original Blender scene is unchanged; its interactive control rig remains in Blender. Chibi has a prepared 48-bone rig with 22 mapped body joints and the original outfit. Every choice uses the shared dance routines; changing the character keeps the audio position. If selections overlap, the latest selection wins. A failed import leaves the previous performer intact.

Import GLB or FBX to use another weighted character. Compatible humanoid skeletons receive the dance library even without embedded animations. Other rigs can play their embedded animation with the music clock; they do not automatically gain compatible joint accents. Static meshes are rejected with an explanation. Embedded textures work offline; external texture dependencies must be embedded before import. Import Mixamo dance accepts compatible GLB/FBX motion and preserves it across character changes. This is not a universal arbitrary-rig retargeter. Asset provenance and Chibi's CC BY attribution are in [ASSETS.md](ASSETS.md).

The three earlier Sketchfab selections remain separate from the 20 playable performers. The white-swimwear download was a static scan with hand/body contacts; its mesh repair is unfinished and it is not offered as a dance-ready character. Helena and the contortionist still await local files. The unfinished scan remains unavailable for playback.

## Export

Export video captures only the rendered scene plus playback audio to WebM (VP9/Opus where supported). Recording runs in real time, targets 60 fps, and uses the current canvas size and volume. Actual frames depend on rendering speed and display cadence. Keep the window visible and don't resize during capture. Stop recording saves a partial clip; the end of the song stops and saves automatically.

## Validation

```powershell
npm test
npm run build
npm run verify
node scripts/verify-characters.mjs
node scripts/verify-franchise-rigs.mjs
node scripts/verify-library.mjs
node scripts/verify-choreography.mjs
node scripts/verify-backups.mjs
node scripts/verify-buildups.mjs
node scripts/verify-show.mjs
node scripts/verify-dance-colors.mjs
node scripts/verify-colors.mjs
node scripts/verify-overlay.mjs
node scripts/verify-controller.mjs
node scripts/verify-overlay-framing.mjs
node scripts/verify-overlay-spill.mjs
node scripts/verify-duet.mjs
node scripts/verify-overlay-effects.mjs
node scripts/verify-new-characters.mjs
node scripts/inspect-hand-alignment.mjs --after
node scripts/verify-character-quality.mjs
node scripts/verify-debbie.mjs
node scripts/record-choreography.mjs
```

The desktop verifier loads the real reference, checks audio play/pause/seek, deterministic skeletal poses, slow/full choreography, layer and palette controls, tempo edits, actual MP3 import, Mixamo motion import and WebM recording. It opens the app during the test and writes screenshots, GPU details, a short recorded clip and a JSON result to `artifacts/`. It uses the included demo and requires FFmpeg for the MP3 fixture. The FBX import check runs when the optional source FBX is installed. A native save dialog is replaced only inside that test.

The character verifier switches through every gallery option, samples five music positions, checks finite moving skeletons, shared mocap, reasonable grounding, preserved playback position, racing selections, and rejected static imports. It saves a rendered preview of every character.

The choreography verifier samples the full reference at 120 Hz on Debbie, Arissa, Chibi, Eve, Grace and Leon, checking joint discontinuities, ground penetration, combination variety and exact seek reconstruction. Leon's turning transitions are also checked at multiple fluidity settings. The recording script captures a real-time buildup/drop preview with audio. Portable builds can be isolated with `AFTERGLOW_PACKAGE_OUT`; `AFTERGLOW_PACKAGE_PATH` selects the executable for `scripts/verify-package.mjs`.

The show verifier checks all six environments and five effect families, exact effect reconstruction, fixed-camera behavior, intensity and reduced-motion controls, and GPU shader compilation. It writes six immersive screenshots to `artifacts/worlds/` and results to `artifacts/show-verification.json`. The visual score lives in `src/show.mjs`; `src/spectacle.ts` owns the environment shaders and reusable effect buffers.

The dance/color verifier uses the Ian Asher demo to check the absence of Booty shake and Twerk pulse in automatic and club routines, moving grounded poses, repeatable color changes and the fixed-palette option. Local demo songs also include TVBOO's Something 4 Ur Mind and the Gasolina remix.

The color verifier checks all nine palette controls, fade continuity including interrupted changes, paused colors, fixed palettes and color pace in the real renderer. Numerical tests sweep every palette at 240 BPM / 60 fps to bound perceptual frame differences, check the full hue range, and check stable lightness and valid RGB output.

The overlay verifier checks native always-on-top state, corner resizing, uninterrupted playback, transparent GPU pixels including bloom, native window alpha, and desktop capture composited over a separate window. It also checks clean-mode controls, the registered recovery callback, studio restoration and caption buttons. Screenshots and results are written to `artifacts/overlay-*`.

The framing verifier compares projected rig joints and camera matrices across all three effects modes, all camera modes, five cue families and six box sizes. It checks unchanged dancer framing, proportional resizing, deterministic seeking and steady locked framing. The desktop spill verifier checks visible effect pixels outside the dancer box, click-through and independent placement.

`src/choreography.mjs` plans combinations; `src/choreographer.ts` composes poses and foot IK; `src/analysis.mjs` is independently testable DSP and planning; `src/retarget.ts` handles rig matching; `src/stage.ts` owns rendering and choreography; `src/audio.ts` owns the audio clock; `src/main.ts` wires controls and capture; `electron/` contains the isolated desktop bridge.

The Debbie verifier checks normalized weights, all 30 finger joints, independent hand movement, preserved PBR materials, all 30 hair bones, smooth hair motion and repeatable seeking. The packaged verifier checks Spider-Man as the startup default and records an imported MP3 through to automatic video save.

The duet verifier checks independent native window bounds and resizing, two distinct characters, one audio owner, playback clock drift, exact paused/seeking positions, song/style updates, shared clean capture and recovery, character changes, and removal/recreation. Results are in `artifacts/duet/`.

Clean capture makes both overlays non-focusable and maintains their native topmost order without taking keyboard focus from the application underneath. Recovery restores focusability, and returning to the studio stops the overlay maintenance. `scripts/verify-clean-topmost.mjs` checks native desktop captures over focused, topmost, maximized and fullscreen foreground windows, plus recovery after deliberate topmost demotion. Results are in `artifacts/topmost/`.

The character-quality verifier checks actual render resolution, MSAA, texture detail/filtering, shadows, transparent pixels, and unchanged character-only lighting under different beats/colors. It measures CPU/GPU frame times with Grace and Leon rendering in separate windows, checks quality synchronization, and writes screenshots and results to `artifacts/quality/`.

## Local music and model brightness

Drop audio files directly into `assets/MP3s/`, or use the **MP3s folder** button to open it. The song menu updates automatically within two seconds; choose a song and press **Load track**. Adding, renaming or removing files does not interrupt the currently playing song. MP3, M4A, WAV, FLAC, OGG, AAC and WebM are supported within the existing 250 MB / 20-minute import limits. Portable builds keep this writable folder beside `Afterglow.exe`.

**Motion → Model lighting** adds a soft fill to the performers, from the original 100% appearance to 200%. It preserves scene lighting and material colors, saves between sessions, and synchronizes to the second dancer.

`node scripts/verify-music-lighting.mjs` checks both added songs, live folder updates during playback, failed imports, model-only pixel brightness, saved controls and second-dancer lighting. Results are written to `artifacts/music-lighting-verification.json`.

Run `node scripts/verify-assets.mjs --minimal` on a fresh clone after building to check the included performer, demo playback, deterministic seeking, gallery images, saved-character fallback, and second dancer. With the full optional collection installed, use `node scripts/verify-assets.mjs` and `node scripts/verify-characters.mjs`. Character-specific research verifiers require their named optional models.

## Saved preferences

Spider-Man (Brand New Day) starts a fresh profile. Successful character changes become the next startup selection, with a separate remembered character for dancer two. Creative controls, palette, layers, quality, reduced motion, volume, looping, demo choice, inspector tab, immersive view, library sort/filter/shelf, and each dancer's overlay preset/hand trails save when changed. Favorites remain saved locally.

Desktop preferences also retain studio and dancer placement/size, overlay mode, clean capture, the second dancer, effect staggering and floating-control placement/open state. Restored window positions are checked against the available displays. Ctrl+Shift+O or the tray icon still restores clean-capture controls. Audio playback and video recording do not start automatically.

Applying a manual BPM/offset saves the beat grid against a SHA256 digest of the audio. It restores when that audio is loaded again, including under another filename; different files with the same name do not share timing. Imported media bytes are not stored as preferences. Browser settings use versioned local storage; native window settings use `preferences-v1.json` in Electron's user-data directory. Invalid settings fall back to defaults.

`scripts/verify-preferences.mjs` uses an isolated profile, sets the controls, closes and relaunches Electron, then checks both UI and runtime state, native windows, independent dancer settings, controller volume, per-track timing and invalid-value recovery. Results: `artifacts/preferences-verification.json`. Existing default/character-specific checks select their intended character explicitly.
