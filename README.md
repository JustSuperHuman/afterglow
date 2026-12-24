# Afterglow Studio

A local Windows music visualizer with a rigged 3D performer, 19 dance styles, full-song lookahead, and layered GPU effects. Built with TypeScript, Three.js and Electron. The desktop app requests the high-performance GPU and Direct3D 11 through ANGLE; this is not a native C++ DX11 engine.

## Run

The repository includes one small performer (Chibi), one TVBOO demo song, and all
19 dance styles: 91 moves keyed in Blender and 62 captured dances. Optional models, songs, Blender projects, and source downloads
live in the ignored parts of [`assets/`](assets/README.md). Installed files are
discovered during development/build, so a fresh clone has no missing-model or
missing-demo menu entries. Restore your optional assets at the documented paths
and rebuild to use the full local library. `npm ci` installs the locked dependencies.

Afterglow opens as a dancer on your desktop with a small set of floating controls. Everything else is in **Settings**.

- **Floating controls** show what is playing, who is dancing and one play button. Rest the pointer on them for the timeline, previous and next, listening, volume, **New take**, **Lock**, **Stage** and **Settings**. Drag them anywhere; at a screen edge they dock and melt into it, and pulling them away sets them loose again. They come back where you left them.
- **Settings** has a page each for Music, Dancer, Dance, Look, Effects, Display and Record, plus How it works. Rarely needed options are folded away. It is a view onto the live dancer, so every change shows immediately, and closing it only puts it away.
- **The dancer** stays above your other windows. **Lock** (<kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>O</kbd>) holds them still and lets every click through. **Stage** gives them a window of their own with the full scene.

The tray icon has the same menu as a right-click on the controls, including **Quit Afterglow**.

**Dancer** is the casting library. Search by name, franchise or creator and star favorites. **Ready** shows every installed character, **Find more** keeps researched characters that still have to be bought or downloaded, and **In preparation** holds unfinished picks. `node scripts/verify-library.mjs` checks the settings window and this gallery, `node scripts/verify-controller.mjs` the floating controls and docking, and `node scripts/verify-preferences.mjs` that everything survives a restart.

```powershell
npm install
npm start
```

`bun run start` also runs a fresh TypeScript check and Vite production build before opening Electron from this checkout. Both commands stop if the build fails. The launcher uses the new `dist/index.html` even if `AFTERGLOW_DEV_URL` was left in the environment; it never launches an older portable executable. `npm run desktop` remains the explicit build-skipping shortcut.

For browser development: `npm run dev`. For the already-built desktop app: `npm run desktop`. Make a portable Windows build with `npm run package`; open `release/Afterglow-win32-x64/Afterglow.exe`.

To install it for your Windows account, close Afterglow and run `npm run install:app`. It builds the current source, installs to `%LOCALAPPDATA%\Programs\Afterglow` and adds Afterglow to the Start menu. Run it again after a change to update. Your settings are shared with `npm start` and left alone, and songs you put in the installed copy's `MP3s` folder are carried over.

The song list starts with your music folder, followed by the included demo songs. To download the TVBOO recording again, install yt-dlp and FFmpeg on PATH and run `npm run reference`, then rebuild. **Add a song** (or dropping a file on the dancer, the controls or Settings) accepts MP3, WAV, M4A, OGG and FLAC, up to 250 MB / 20 minutes. Audio is decoded in memory and analysis stays on the machine.

<kbd>Space</kbd> plays and pauses. On stage, <kbd>F</kbd> fills the screen and <kbd>Esc</kbd> returns. In Settings, the lanes under Music seek when clicked, and Shift-click on the sound adds or removes a drop. **Fix the timing** corrects the tempo and first beat.

## Live input (Spotify or any player)

The desktop app opens already listening to **system audio**. Start Spotify, a browser, or any player and the dancer follows automatically. A saved microphone is never opened automatically. The button in the controls stops and starts listening, as does the Live switch under Settings → Music, where another audio input can be chosen. Browser development requires an explicit click and an available input. Loaded tracks work exactly as before; loading one leaves live mode, and turning listening off returns to the track you had loaded.

- **This computer** listens to your computer's output (Windows loopback, desktop app only), so Spotify, Tidal, YouTube or a DJ app play at their own quality. Afterglow only analyzes a copy and never plays it back. Spotify's DRM means it cannot be read directly; this is the supported way to follow it.
- **Audio inputs** (a mixer, an interface, a microphone) are listed too. Browser echo cancellation, noise suppression and automatic gain are switched off.

Live mode cannot read ahead, so it works differently from a loaded track:

1. The same features are computed as the sound arrives, at 11,025 Hz, by `src/live.mjs` (about 2% of one CPU core).
2. Tempo locks within about 7 seconds. It is re-estimated every second over the last 12 seconds, and the kick decides between the beat and the offbeat. The beat clock is steered gently, by at most 5% (12% for a grid half a beat out), so the dance never jumps. Breaks without kicks coast on the locked tempo. A different tempo held for three seconds relocks the clock. Before the first drop, this includes the other octave; a sparse intro can suggest half time.
3. **Builds are predicted.** Bass held back while the top end, the level or the snare density climbs marks a build. The drop is expected on the next 16-count phrase line, or 16 counts after the build began when no phrase line has been heard yet. A pre-drop gap moves the expectation to the next beat. The dancer rises, lifts, surges and freezes toward it, and the riser follows it. A build that overruns is extended twice, by 4 and then 8 counts, before it is let go.
4. **Drops fire on arrival and count on confirmation.** A drop needs the bass back near full and a clear step above both the preceding 16 counts and the last 4. It fires within the first fifth of a second of the beat, so the release, flash and hop land on the drop itself. Eight counts later it is re-judged with the offline detector's own score: loudness gain, the intensity missing over the previous 32 counts, the rise before it, and level against the song so far. It must have been withheld for eight counts and still be held. Only then does it count; otherwise it is retracted. A clearly bigger arrival within 24 counts moves a drop instead of adding one. Acts, signature-move debuts and the backup dancers' entrance at the third drop follow the live count. There is no high-five finale, because the end of the song is unknown.
5. Choreography is replanned when the score changes (a phrase, a build, a gap, a drop), 32 counts ahead of the beat being heard. Moves already started carry on; a drop or build hands over at the next count.

**Drop now** (<kbd>D</kbd>), **Not a drop** (<kbd>Shift</kbd>+<kbd>D</kbd>) and **New song** (<kbd>N</kbd>) correct the count during a set. Pending drops are shown faded until confirmed. A silence of 1.2 seconds, after at least 30 seconds of a song, starts a new song and a new count. Pausing the player for that long does the same; use **New song** when tracks run together without a gap. Use **Picture timing** under Music → Fix the timing for Bluetooth or other output latency. Recording films loaded songs only; for live sets, keep the dancer on the desktop and record your screen.

On the synthetic test sets (100–174 BPM, very quiet to clipped) every drop is counted exactly, placed on its beat and fired about half a beat after it lands. On the five local songs, live counting agrees with the full-song offline pass on 9 of its 14 drops, with 2 extra. It cannot use the whole song, so expect an occasional miss or early lift; the correction keys are there for that. `node scripts/diagnose-live.mjs` streams local songs through the live analyzer and prints both passes. `node scripts/verify-live.mjs` checks system-audio capture, a 45-second live set (tempo lock, build prediction, the drop firing and counted once, manual correction) and the return to file playback in the production app.

## On the desktop

The dancer lives in a clear window above your other apps. Drag directly on them to move them (the cursor becomes a grab hand); four corner marks appear nearby, and dragging any edge or corner resizes. The marks set the dancer's size and place only: effects spill across the display without shrinking them, and clicks outside the frame reach whatever is behind.

**Lock** hides the marks and passes every click through, which is also what you want for a clean recording in OBS. **Ctrl+Shift+O**, the controls or the tray icon unlock again. If another app owns the shortcut, use either of the other two.

**Settings → Effects → On the desktop, show** chooses between the dancer and their effects (the default: nothing stands behind them, and effects stay close), a portal into the scene, softer bursts (small, low-brightness, without scenery, rings or comets) and only the dancer. **Hand trails** is a separate switch and works in all four. Both apply to both dancers.

**Settings → Dancer → Second dancer** brings in another performer with their own place and size. Both follow the same song, seeking, tempo and dance style, and only one window produces sound. The second dancer's effects can run two beats behind the first. Taking the stage hides them; they return with the desktop.

How it works: each dancer window covers its display and is passive outside the dancer's frame. The floating controls are another clear window over one display's work area, in which the card, its docked shapes and the move between them are one drawing (`src/dock.mjs`, `src/controls.ts`); `electron/controller.cjs` follows the pointer and lets only the card take clicks. Settings is drawn by the dancer's own page into its own window (`src/settings-view.ts`, `electron/settings-window.cjs`), so controls act on the stage directly.

## How music directs movement

1. A worker analyzes the entire track at 11,025 Hz, computing FFT spectral flux, energy, bass, treble, waveform and 24 logarithmic frequency bands.
2. Autocorrelation proposes a tempo; a whole-track tempo/phase search refines it. Beat anchors move slightly toward nearby transients. This assumes a mostly stable underlying tempo; manual correction is available for ambiguous or half-time estimates.
   **Drops** are found as sustained arrivals. The detector scores every beat by how far loudness and bass rise above the 16 counts before it, looking past any fill or silent gap in between. It adds how much intensity was missing over the preceding 32 counts and any climb in the build. A drop must reach near the song's peak loudness and stay there. Re-entries after a one-bar fill inside an ongoing drop score near zero and are ignored. The arrival is placed where full level lands, preferring the bar's downbeat, and phrases are re-aligned so each drop starts its own phrase. Shift+click the waveform to add a drop, or Shift+click a marker to remove one. Corrections are saved per audio file, like a manual beat grid; manual markers are gold.
   **Builds** are measured before each drop, 8 to 32 counts depending on how long the drop's bass or level is held back. Each build records snare-roll speed per beat and any silent gap before the drop. Tension rises with elapsed build time, brightness and roll density, and never relaxes until the release. The dancer gathers and reaches, surges over the last four counts (at double time wherever a move's steps can take the speed), freezes exactly on the gap, then releases. During the build the body coils forward with shoulder and arm pops on the snare roll. The drop opens the chest and arms with a small hop. Lights pop with the roll, dim in the gap, and flash on the drop, and the studio camera shakes briefly (never in the overlay, never with a locked camera). The riser spans the whole measured build. The timeline shows builds along the top of the waveform.
   **Beat accents** follow detected kick (below 150 Hz) and snare/clap/hat (1.5–5 kHz) onsets rather than only the beat grid, so they land on syncopations and fills. Kicks add a knee bounce resolved through the foot IK, so planted feet stay on the floor.
   **Lead line.** A harmonic/percussive split finds mid-range harmonic content that moves in pitch and swells like syllables. Where it is strongest, choreography favors arm and flow moves with stronger upper-body layering, and syllable onsets tilt the head and chest. It cannot tell a sung vocal from an expressive synth lead, and it is not stem separation. The timeline shows these passages along the bottom of the waveform.
3. Phrase energy and upcoming drops shape the choreography. A 16-count phrase is two eight-count moves, or an eight with two four-count accents before or after it, or one move held through, and each style favors its own shapes. Recent-move penalties and a look several moves ahead keep a song varied without rough links.
4. Every move belongs to a style and is made for certain parts of a song: grooves and drives, answers, drops, builds, quiet passages. For each phrase the director picks from the section's style by part, energy, tempo and family, prefers what has not been danced yet, and compares entry and exit poses, joint speeds and foot contacts to choose the smoothest link. A move that starts on one side can come straight back on the other, once. Moves hold for whole phrases of 8 or 16 counts, with 4-count calls and answers in between.
   Each style also has a **routine**: 64 counts that join its moves into one long phrase. Half a routine at a time takes a section, the rest follows later in the song, and the single moves get their turn in between. Drops, builds and changes of style always take priority.
   One count of a move is one beat. The director never stretches a move to fit: it dances it at an exact half, single or double rate, whichever is nearest the tempo the style lives at. The dancer runs 50 ms ahead of the song, because a hit is seen when the limb stops, so poses are complete on the beat. Between two moves the feet step to their new places one after the other. The last push before a drop doubles its count with the snare roll, using a move that stays readable at that speed, and each drop lands on a move made for impact.
5. Quintic transitions and loop seams blend continuously. Each transition keeps a stable quaternion rotation path through turns. A smooth beat clock hits detected transients without abrupt clock-speed changes. Small hips/spine/shoulder/head accents propagate with short delays for follow-through.
6. Contact-aware two-bone leg IK steadies supporting feet; ground correction preserves jumps. Every skeletal pose comes from the audio clock, including holds, blends and foot plants, so pausing and seeking reconstruct the same pose. This is heuristic contact correction, not a physics or cloth simulation.
7. A full-song visual score moves through ten 3D worlds. Nebula sanctuary has drifting rock and floating ruins. Aurora curtains hang over mountains and a lake. Hyperspace is a tunnel of gates, and Neon cathedral a vaulted nave with stained glass. Black sun is a black hole that bends the light around it, and Prism garden splits a beam through a field of crystal. Outrun horizon, Copper bars, Plasma arcade and Checker tunnel are the retro four. Each one listens: the last three seconds of the song's spectrum travel through it as light, terrain or moving blocks. The floor mirrors the world and the dancer. Worlds crossfade by phrase, buildups close the portal, and a drop throws it open and bends the picture with a ring of moving air. Five timed effect families add light fans, 2,400-particle starbursts, floor echoes, comet cascades and risers. Effects follow transient-aligned beats with spacing around major impacts, and quiet passages leave room to breathe. Everything is reconstructed from the audio clock when seeking, without accumulated emissions. The worlds are in `src/worlds-classic.ts` and `src/worlds-retro.ts`, built with `src/world-kit.ts`; `src/scenery.ts` runs them along with the portal, the floor, the ribbons and the stage lights.

   The worlds belong to the stage. On the desktop the dancer shares the screen with your work, so nothing stands behind them unless you choose the portal.
8. Twelve more effects each belong to one part of the song, planned from the same analysis in `src/moments.mjs` and drawn entirely on the GPU in `src/moment-effects.ts`:

   | Part | Effects |
   |---|---|
   | Intro | Stardust |
   | Groove | Floor ripples, Laser fans |
   | Vocals | Voice ribbons, which follow each sung or lead line |
   | Build | Vortex, Countdown rings, Blackout |
   | Drop | Flame jets, Confetti (from the second drop on) |
   | Break | Falling petals |
   | Finale | Fireworks, Sky lanterns |

   The build effects end exactly on the drop, and the blackout uses the song's own silent gap when it has one. The portal, crystals, ribbons and floor lights also come and go with the song: nearly bare for the intro, full on the drops, and cleared away again for a break. On the desktop, **Softer bursts** keeps only the gentle ones (stardust, ribbons, petals and lanterns), and **Only the dancer** hides them all.

**Dancer → Backup dancers** adds two backup performers at the third drop: choose **Same as lead** or any installed character. They load and are retargeted as soon as they are chosen, not at the drop, and they perform the lead's own plan. With **Enter two beats apart** (default), they follow the same two-beat step as Stagger explosions. The first backup enters and dances two beats behind the lead, and the second four beats behind, a canon that ripples across the stage. Without staggering, both enter on the drop in unison. They slide in from the wings to marks upstage left and right. Same as lead follows character changes. The setting is saved, and the second overlay dancer receives its own backups through the shared settings. Tracks with fewer than three detected drops have no backup entrance; the Motion tab says how many drops were detected. `node scripts/verify-buildups.mjs
node scripts/verify-live.mjs` loads a local song and checks detected drops, build arcs (surge and freeze before every drop), the Surge and Release states, exact seek reconstruction, Shift+click drop editing and the frame rate. Set `AFTERGLOW_BUILDUP_SONG` to test another file. For tuning, `node scripts/diagnose-drops.mjs` analyzes every song in `assets/public/audio` and `MP3s`, and `python scripts/plot-drops.py` (requires matplotlib) plots energy, bass, builds, lead line and drops to `artifacts/drops/`. `node scripts/verify-backups.mjs` checks the act tiers, preloading, the staggered and unison entrances, the canon against the lead's pose, grounding, chosen characters and removal. Screenshots and results are in `artifacts/backups/`.

Once the backups enter, occasional group phrases bring all three onto the same count. They smoothly catch up, dance together, and ease back into the stagger without reversing their animation clocks. During the last six seconds (or twelve beats for faster music), the crew closes ranks and the lead high-fives both backups, holding contact at the end. The meeting point adapts to each rig's arm reach. All cues use song time, so pause, seek, loop and export reconstruct the same choreography. A very late third drop skips phrases or a finale that would not have room to complete. The Motion tab reports group moves and the finale automatically; no extra setting is needed.

**Couples dance.** In the longer gaps between group phrases, the backups take turns partnering the lead for a two-person motion capture: four salsa couple takes and two chicken dance duets from the CMU database. Both walk into hold between the lead's mark and the partner's, dance the two halves of the capture on its recorded floor paths, and walk back; the other backup steps wide. **Dancer → Partner dances** rotates through all of them, plays one chosen dance every time, or turns them off. Couples dances end before the finale, and a marshmallow team routine or workout in the same window takes precedence. They need the optional group-move library (`assets/public/motions/group.json.gz`, from `node scripts/fetch-group-motions.mjs`), which loads on first use.

The backup verifier also checks synchronized poses, seek recovery, frame-by-frame transitions, and palm contact with different character proportions.

**Dance styles.** The Dance page has 19 on four shelves: **Street** (Krump, Breaking, Hip-hop), **Illusion** (Tutting, Pop & lock, Glitch, Gliding, Liquid, Smooth flow), **Club** (House, Jumpstyle, Amapiano, Afro-Latin, Disco, Party) and **Stage** (Vogue, Waacking, Pop star, Contemporary). Showcase, the default, casts a style for each part of the song, contrasts neighbors, and avoids giving back-to-back drops the same one; only Liquid, Gliding, Contemporary and Smooth flow carry near-silent passages. The list under the cards names every move of the chosen style and lights the one on stage. Each card shows its style's dancer moving, and a dot marks the style on stage. What each style is suited to, and how the drums reach the body on top of its moves, is set in `src/styles.mjs`.

**New take** choreographs the same song again with different moves around the same builds and drops. The back button returns to earlier takes, and each song remembers the take you left it on.

Every one of the 153 moves lives in exactly one style. Ten styles are keyed in Blender and use only their own moves, listed in `src/moves.mjs` by the installer described in [Dance styles in Blender](#dance-styles-in-blender). The other nine (Breaking, Hip-hop, Pop & lock, Smooth flow, House, Afro-Latin, Disco, Party and Pop star) dance the 62 captured moves in `src/motions.mjs`, and borrow from each other for the parts of a song their own do not cover.

The studio loads the captured dances from `captured.bin.gz` (6 MB), packed from the full 36 MB library that the native app and the browser port read. After the library changes, run `node scripts/pack-dances.mjs`; it checks every joint against the original before it writes.

Flow controls transition duration, Variety controls how often the moves change (held through a 16-count phrase at the low end, answered in fours at the high end; for an imported library it layers one move's arms over another's steps), and Beat accents controls musical emphasis. The timeline has a lane each for the song's parts, the moves, the effects and the sound; clicking any of the first three seeks there.

Look → Scene selects the automatic full-song journey or pins one of the ten environments. The **Effects** page sets the strength of every timed effect, says what is playing or coming next, and lists the twelve song-part effects with a switch, a preview button and how often each plays in the loaded song. Previews play on stage right away, with or without a song. Reduced motion also reduces the speed, spread and brightness of new effects. Locked camera now holds its position through builds and drops. Existing scene-layer switches also control the new geometry, lights and particles. Balanced quality halves the new starburst particle count.

Nine palettes are available: Ultraviolet, Aurora, Inferno, Lagoon, Sunset, Candy, Citrus, Ember and Moonstone. Colors drift from palette to palette by default; Flow through the spectrum is a continuous hue sweep, and Stay on this palette keeps the chosen colors. All animated modes vary three coordinated color paths, including their relationships and saturation, while keeping perceived brightness steady. Color speed offers Very slow, Slow (default) and Flowing. There are no bar-line holds or color cuts. Manual palette, mode and pace changes fade from the current rendered colors over 3.2 seconds, even when interrupted by another choice. Portals, backgrounds, particles, lights, halos and floor rings share the score. After an intentional control fade, pausing freezes colors; seeking restores their music-clock state. Reduced motion slows the score another fourfold. Perceptual interpolation uses [Oklab](https://bottosson.github.io/posts/oklab/) with chroma reduction at the display gamut boundary, implemented in `src/colors.mjs`.

Automatic picks the highest quality. The dancers get a picture of their own that covers just them, at twice the screen's resolution with up to 4× MSAA, 4096-pixel self-shadow maps and maximum texture anisotropy. The scenery around them is drawn once, at the screen's own resolution, and one last pass joins the two, adds the glow and applies the screen finish (`src/pipeline.ts`). A neutral studio environment supplies material reflections without adding a visible background. High draws the dancers at 1.5× with 2048-pixel shadows; Balanced draws them at 1× without MSAA or shadows. The dancers' picture is limited to 16 million pixels and the scenery to 8.3 million. Character-only capture disables bloom and animated colored lighting; soft-explosion mode also uses steady neutral character lighting.

The director arranges and links finished moves; it does not generate new human motion with a learned model or separate drum stems. Tempo and drop detection are estimates and can need manual correction for a particular track.

## Dance styles in Blender

`scripts/dances/` holds the ten keyed styles. Every move is a short Python function that keys a control rig in Blender: steps, slides and pivots for the feet, weight and height for the hips, chest and head, and arms aimed by direction with a chosen palm and hand shape. Blender's own animation is baked at 60 fps, 30 frames to a count.

```powershell
sh scripts/dances/all.sh                 # build all ten styles side by side, about half a minute
node scripts/dances/install.mjs          # write the bundle, src/moves.mjs and the card pictures
node scripts/dances/captured.mjs         # photograph the captured styles for their cards; install afterwards
sh scripts/dances/sheets.sh vogue krump  # build some styles and draw a contact sheet of each
```

Set `WITH="strip blend"` to also render the card pictures and save an editable `assets/dances/<style>.blend`. Every move is an action on the same rig. The `.blend` files are for looking and experimenting: the installer reads what the scripts build, so a change has to go into `scripts/dances/styles/<style>.py` to reach the studio.

- `dancer.py` is the rig and the vocabulary (`step`, `slide`, `air`, `turn`, `arm`, `hips`, `chest`, `ripple`, `reflect`, `chain`). It limits how fast a joint may turn, so nothing flips between two frames.
- `build.py` bakes a style and prints what needs a look: feet that slip while planted, joints that turn too fast, hands inside the body, loops that do not close, and how far a move travels.
- Each clip carries its own floor plan: where the hips go and where each ankle stands, slides or leaves the floor. The studio scales it to the performer's height, so nothing about the feet is guessed.

`node scripts/measure-dance.mjs --style vogue,krump` dances whole songs and scores them: beats met, when moves land, foot slide, the fastest joint turn and how many moves get used.

## Captured dances

This is how twelve of the dances in the earlier library were made. The same tools track the exercise clips.

`scripts/mocap/` turns a dance video into a dance for the library. The twelve shipped dances are cut from thirteen YouTube videos (credits in [ASSETS.md](ASSETS.md)).

1. `capture.py` follows one dancer and estimates an SMPL body pose for every frame with NLF, on the GPU.
2. `solve.py` bridges lost frames and repeated frames, finds the floor from where the feet rest, builds a gravity-aligned world, low-passes each joint, retargets the rotations onto the canonical Mixamo rest pose, and sets a hip height that keeps the supporting foot on the floor while keeping real airtime. Edited compilations are split at their jump cuts (`--cuts`).
3. `audiogrid.py` measures the soundtrack's tempo and kick phase. `beatsync.py` then lets the dancer's own movement remove audio/video offset and drift, and resamples the take at 15 frames per count: 30 fps at the 120 BPM the stage assumes for every clip. Styles that bounce on every beat (shuffle, house, party steps, afro, toprock) are placed by that bounce, which also settles beat against off-beat: in the cleanest sources the hips are lowest 0.06 of a beat after the kick. Styles without a steady bounce (Charleston, disco, locking) are marked `"anchor": "landing"` in `sources.json` and placed by their landings instead: the limbs are slowest 0.04 of a beat before each beat and off-beat, where a step or a hit arrives, and the take moves by less than a quarter beat to put them there.
4. `compose.py` cuts phrases named in `dances.json` on their count one, crossfades any splice just ahead of the bar line using the real follow-through and lead-in, and writes each dance with the 0.32 s loop tail the stage expects.
5. `install-dances.mjs` appends the dances to `assets/public/motions/library.json.gz` and records their sources in both `sources.json` files. `node scripts/pack-dances.mjs` then packs them for the studio; give each new dance a home style in `src/styles.mjs`.

```powershell
# one-time: uv venv --python 3.12 .cache/mocap/venv, then torch (CUDA), numpy, scipy, opencv-python, librosa
# model: .cache/mocap/models/nlf_l_multi_0.3.2.patch6.torchscript (github.com/isarandi/nlf releases)
$py = ".cache/mocap/venv/Scripts/python.exe"
& $py scripts/mocap/capture.py assets/reference/dance-videos/<id>/video.mp4 assets/reference/motions/captured/<id>.npz
& $py scripts/mocap/solve.py assets/reference/motions/captured/<id>.npz assets/reference/motions/takes/<id>.npz
& $py scripts/mocap/audiogrid.py assets/reference/dance-videos/<id>/video.mp4
& $py scripts/mocap/beatsync.py <id>
& $py scripts/mocap/compose.py --sheet scripts/mocap/dances.json
& $py scripts/mocap/verify-dances.py
node scripts/mocap/install-dances.mjs
node scripts/pack-dances.mjs
```

`phrases.py` scores every eight-count phrase of a take (tracking quality, facing, speed) and `beatsheet.py` draws one pose per beat, for choosing blocks. `phrasing.py` estimates count one from where the soundtrack changes and from where the steps change, `labels.py` reads when the caption changes in a step-by-step video, and `beatcheck.py` reports how a take's bounce and landings sit on its beat grid (it decides the anchor). `review-take.mjs` renders any stretch of a take beside its source video. `review.mjs` renders a clip through the app's own retargeter and Choreographer, optionally beside its source video; `review-dances.mjs` does that for every dance. `showcase.mjs` films the dances in the real studio to a song, one performer per dance, frame-exact against the audio.

Checks: `verify-dances.py` confirms each dance's length, tracks, grounding and timing (bounce or landings, whichever placed it); `roughness.mjs` compares temporal smoothness with the Mixamo takes; `tests/choreography.test.mjs` covers exact rates and phrase resumption; `node scripts/verify-section-routines.mjs` plays every routine on real rigs. `native/export-counted-fixtures.mjs` with `Afterglow.Checks --counted` holds the native planner to the same routine windows.

### Exercise demos

The same capture reproduces an exercise clip move for move. `node scripts/mocap/exercise-demo.mjs` renders each clip in its list beside a studio character repeating it, on the clip's own clock (`artifacts/exercise-demo/justgains-exercise-demo.mp4`), and `python scripts/mocap/exercise_check.py` then measures the result on the character: how far planted feet stray, how steady the hands and head are, and how far each limb's angle in the picture is from the clip's. An exercise differs from a dance at every step:

- `capture.py --threshold 0.01`: a lone rendered figure on a white background is an unusual "person", and the detector drops it on many frames at its normal confidence.
- `solve.py --planted`: feet that never move mark only two spots on the floor, so the up direction comes from balance (through a slow repetition the centre of mass stays above the feet). The camera is taken to be level unless the toes stand far apart across the picture, as in a lunge seen from the side: under the hips they are too close together to say how the picture is rolled.
- `solve.py --trunk`: SMPL's spine, neck and collar joints sit elsewhere than the dance rig's and its chain zigzags, so copying their directions carries the chest and head several centimetres forward (an arched back, a craned neck). With this switch the trunk turns by the captured amount from the rig's own rest pose, and the lumbar bones lean so that the line from mid-hip to the neck points exactly where it did in the capture. The dances are solved without it and are unchanged.
- `exercise_clip.py` first makes the estimator's body behave like a character's, without moving where any bone points. `limit_collars` keeps each collarbone within what a collarbone does (the estimator turns it 40 to 60 degrees for an overhead reach, with a roll about its own length; a character's collar carries the whole shoulder girdle) and hands the rest to the upper arm. `hinge_limbs` makes elbows and knees hinge: the estimator lets them turn freely and came out bending an elbow up to 30 degrees off the upper arm's own hinge, which bends a character's elbow sideways through its anatomy; the upper bone is turned about its length until its hinge lies across the bend, the lower bone becomes a pure hinge, and what it gave up shows as the turn between forearm and hand.
- `exercise_clip.py`: source timing with no beat grid. The clip is one period of a loop, so every joint is low-passed round the loop (wrists hardest), which removes frame-to-frame jitter and the jump at the seam. `--symmetric` averages the turn of each wrist and the twist of each forearm with the other side's mirror image, for lifts where equipment hides the hands; where the arms point stays as captured.
- `exercise.ts` (the player, used by `review.ts` with `planted=1` and `prop=`) works on the character's own skeleton and skin:
  - Planted feet: the ball of each planted foot is pinned to one place, the sole laid flat with its turn-out held, and the knee re-bent to reach it. When a heel lifts, the foot turns about the ball and the toes stay flat on the floor.
  - Hands: the handle is laid across the palm under the knuckles, each finger joint closes until its segment touches the handle (finger and palm thickness are measured from the skin), and the thumb is searched for the pose whose pad rests on the index finger with nothing inside anything else. Dumbbells sit in that grip; a barbell is one level bar through both hands, resting on its plates at the bottom of the lift and kept in front of the legs, with the arms re-reached to it.
  - Fingers: `repairFingers` mends a loaded rig whose fingertip skin lies behind its last finger joint. Both Color dancers had that fault until their export was corrected (see ASSETS.md); on the current builds it finds nothing to do.
  - Resting hands: `restHands` keeps an empty hand that the clip puts on or inside the body (hands on hips in a lunge) resting on the skin. The body is the character's own skin carried by its bones; a hand within 6 cm of it is brought out, laid along it within a 62 degree wrist limit and set down, and fingers only ever flex toward the palm. Off whenever equipment is held; `contact=0` shows the captured pose.

`python scripts/audit-color-poses.py --character mr-color` replays every exercise clip's poses from the player on the model file (same skin as the shader: pose correctives, linear skin, dual-quaternion share) and reports creased, stretched and squeezed skin by body region, with clay close-ups of the worst frames (`--sheet`, `--show knee:stretched`, `--at LeftForeArm`). `node scripts/mocap/compare-correctives.mjs` draws the same frames with the pose correctives off and on.

`node scripts/mocap/review-still.mjs` renders single frames for close inspection (free camera, a camera that follows a bone, rest pose, joint markers, skin coloured by bone, measurements). Add an exercise by putting its clip in `assets/reference/exercise-videos/<name>/video.mp4` and a line in the demo script's `program`. These clips are demos only: they are not in the motion library.

## Characters and motion

**Claudia** is available locally in the character chooser, matching the supplied
orange-shirt video and Claudia.gallery's face/hair references. Her detailed
T-pose model has articulated fingers, a fitted editable Rigify control rig,
optimized embedded PBR textures, and verification against all 50 shared
motions in the native renderer. See
[her source workspace and checks](assets/characters/claudia/README.md).

The Dancer page is a gallery of every installed model, which can include Spider-Man (Brand New Day), Samus, Mario, Hornet, Grace, Leon, Debbie, the requested Chibi idle, Arissa, Eve, Medea, Claire, Lola, Erika, AJ, Amy, Megan, Remy, X Bot and Y Bot. Spider-Man (Brand New Day) is the default performer; later character selections are remembered. Debbie’s original Auto-Rig Pro deformation weights are preserved in a portable skeleton: 136 authored deformation bones plus 30 added hair bones, with 52 body/finger joints mapped to the motion library. Her packed skin, clothing, eye and hair textures are embedded; hair, eyebrow and eyelash alpha masks remain visible offline. Ten three-bone hair chains use deterministic delayed head motion for soft follow-through. The original Blender scene is unchanged; its interactive control rig remains in Blender. Chibi has a prepared 48-bone rig with 22 mapped body joints and the original outfit. Every choice uses the shared dance routines; changing the character keeps the audio position. If selections overlap, the latest selection wins. A failed import leaves the previous performer intact.

Import GLB or FBX to use another weighted character. Compatible humanoid skeletons receive the dance library even without embedded animations. Other rigs can play their embedded animation with the music clock; they do not automatically gain compatible joint accents. Static meshes are rejected with an explanation. Embedded textures work offline; external texture dependencies must be embedded before import. Import Mixamo dance accepts compatible GLB/FBX motion and preserves it across character changes. This is not a universal arbitrary-rig retargeter. Asset provenance and Chibi's CC BY attribution are in [ASSETS.md](ASSETS.md).

The three earlier Sketchfab selections remain separate from the playable performers. The white-swimwear download was a static scan with hand/body contacts; its mesh repair is unfinished and it is not offered as a dance-ready character. Helena and the contortionist still await local files. The unfinished scan remains unavailable for playback.

## Export

**Record** films only the rendered scene plus playback audio to WebM (VP9/Opus where supported). A desktop dancer takes the stage for it and goes back afterwards. Recording runs in real time, targets 60 fps, and films at up to twice the window's size, at the current volume. Actual frames depend on rendering speed and display cadence. Keep the window visible and don't resize during capture. Stop recording saves a partial clip; the end of the song stops and saves automatically.

## Validation

```powershell
npm test
node scripts/measure-rhythm.mjs --check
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

The show verifier checks the ten environments (six classic, four retro) and five effect families, exact effect reconstruction, fixed-camera behavior, intensity and reduced-motion controls, and GPU shader compilation. It writes one full-window screenshot per world to `artifacts/worlds/` and results to `artifacts/show-verification.json`. The visual score lives in `src/show.mjs`; `src/spectacle.ts` owns the environment shaders, the screen-finish pass and reusable effect buffers.

The retro worlds (Outrun horizon, Copper bars, Plasma arcade, Checker tunnel) run on the song's beat clock rather than wall time: the outrun grid advances one row every two beats and its sun slices every four, copper bars swing over eight beats, plasma colors cycle every eight, and the tunnel moves half a ring per beat. Reduced motion slows them to quarter speed, still on the bar. The auto journey uses them as accents (builds, drops, outros); *Auto · classic worlds* and *Auto · retro arcade* keep one family with identical scene timing. **Screen finish** adds CRT scanlines, fringing on detected kicks and drops, and a tape-tracking band that sweeps exactly across each crossfade; *Auto* only applies it while a retro world is on screen, and the transparent desktop overlay never uses it.

Retro controls (Look → Screen finish): **Strength** (0–150%), independent **Scanlines**, **Beat fringing**, **Tape tracking** and **Film grain** toggles, **Retro speed** (half-time, on the beat, double-time; power-of-two rates so cycles stay on the bar line) and **Retro beat pulse** (how hard kicks and drops push the retro backdrops). Retro cycles count from the phrase grid, so 2-, 4- and 8-beat patterns restart on bar one. The finish logic lives in `src/retro.mjs` as pure functions of song time and is covered by `tests/retro.test.mjs`.

**Sync** (Output tab): the picture follows what you *hear*, not what the audio graph has scheduled. Playback time comes from the Web Audio output timestamp, which includes the device latency the system reports (about 70 ms on a typical wired output, often 150 ms or more on Bluetooth) and smooths the clock's ~30 ms update steps. It holds at the seek point until sound emerges and never steps backwards. Turn off *Match my speakers* to use the raw graph clock, and use the ±150 ms slider to trim any remaining offset (positive values delay the picture). Video export always uses the exact graph clock, because the recorded audio never passes through the output device.

The dance/color verifier uses the Ian Asher demo to check the absence of Booty shake and Twerk pulse in automatic and club routines, moving grounded poses, repeatable color changes and the fixed-palette option. Local demo songs also include TVBOO's Something 4 Ur Mind and the Gasolina remix.

The color verifier checks all nine palette controls, fade continuity including interrupted changes, paused colors, fixed palettes and color pace in the real renderer. Numerical tests sweep every palette at 240 BPM / 60 fps to bound perceptual frame differences, check the full hue range, and check stable lightness and valid RGB output.

The overlay verifier checks native always-on-top state, corner resizing, uninterrupted playback, transparent GPU pixels including bloom, native window alpha, and desktop capture composited over a separate window. It also checks clean-mode controls, the registered recovery callback, studio restoration and caption buttons. Screenshots and results are written to `artifacts/overlay-*`.

The framing verifier compares projected rig joints and camera matrices across all three effects modes, all camera modes, five cue families and six box sizes. It checks unchanged dancer framing, proportional resizing, deterministic seeking and steady locked framing. The desktop spill verifier checks visible effect pixels outside the dancer box, click-through and independent placement.

`src/choreography.mjs` plans combinations; `src/choreographer.ts` composes poses and foot IK; `src/analysis.mjs` is independently testable DSP and planning; `src/retarget.ts` handles rig matching; `src/stage.ts` owns rendering and choreography; `src/audio.ts` owns the audio clock; `src/main.ts` connects the stage, the settings (`src/settings-view.ts`) and the floating controls (`src/controls.ts`, shapes and docking in `src/dock.mjs`); `electron/` contains the isolated desktop bridge.

The Debbie verifier checks normalized weights, all 30 finger joints, independent hand movement, preserved PBR materials, all 30 hair bones, smooth hair motion and repeatable seeking. The packaged verifier checks Spider-Man as the startup default and records an imported MP3 through to automatic video save.

The duet verifier checks independent native window bounds and resizing, two distinct characters, one audio owner, playback clock drift, exact paused/seeking positions, song/style updates, shared locking and unlocking, character changes, and removal/recreation. Results are in `artifacts/duet/`.

Locking makes both dancers non-focusable and maintains their native topmost order without taking keyboard focus from the application underneath. Unlocking restores focusability, and taking the stage stops the maintenance. Set `AFTERGLOW_HIDDEN=1` to run this and the overlay check without the parts that need visible windows. `scripts/verify-clean-topmost.mjs` checks native desktop captures over focused, topmost, maximized and fullscreen foreground windows, plus recovery after deliberate topmost demotion. Results are in `artifacts/topmost/`.

The character-quality verifier checks actual render resolution, MSAA, texture detail/filtering, shadows, transparent pixels, and unchanged character-only lighting under different beats/colors. It measures CPU/GPU frame times with Grace and Leon rendering in separate windows, checks quality synchronization, and writes screenshots and results to `artifacts/quality/`.

## Local music and model brightness

Drop audio files directly into `assets/MP3s/`, or open it from Settings → Music. The song list updates automatically within two seconds; click a song to play it. Adding, renaming or removing files does not interrupt the currently playing song. MP3, M4A, WAV, FLAC, OGG, AAC and WebM are supported within the existing 250 MB / 20-minute import limits. Portable builds keep this writable folder beside `Afterglow.exe`.

**Look → Light on the dancer** adds a soft fill to the performers, from the original 100% appearance to 200%. It preserves scene lighting and material colors, saves between sessions, and synchronizes to the second dancer.

`node scripts/verify-music-lighting.mjs` checks both added songs, live folder updates during playback, failed imports, model-only pixel brightness, saved controls and second-dancer lighting. Results are written to `artifacts/music-lighting-verification.json`.

Run `node scripts/verify-assets.mjs --minimal` on a fresh clone after building to check the included performer, demo playback, deterministic seeking, gallery images, saved-character fallback, and second dancer. With the full optional collection installed, use `node scripts/verify-assets.mjs` and `node scripts/verify-characters.mjs`. Character-specific research verifiers require their named optional models.

## Saved preferences

Spider-Man (Brand New Day) starts a fresh profile. Successful character changes become the next startup selection, with a separate remembered character for dancer two. Creative controls, palette, layers, effect switches, dance style, quality, frame rate, reduced motion, volume, looping, the last song played, the open settings page, library filter and shelf, what shows on the desktop and hand trails save when changed. Favorites remain saved locally.

Desktop preferences also retain whether the dancer was on the desktop or on stage, their place and size in each, the lock, the second dancer, effect staggering, the settings window and where the floating controls were, docked or not. Restored positions are checked against the available displays. System-audio listening starts automatically. Loaded-file playback and video recording still require an explicit action.

Applying a manual BPM/offset saves the beat grid against a SHA256 digest of the audio, as do drop corrections and the chosen take. It restores when that audio is loaded again, including under another filename; different files with the same name do not share timing. Imported media bytes are not stored as preferences. Browser settings use versioned local storage; native window settings use `preferences-v1.json` in Electron's user-data directory. Invalid settings fall back to defaults.

`scripts/verify-preferences.mjs` uses an isolated profile, sets the controls, closes and relaunches Electron, then checks both UI and runtime state, native windows, both dancers, the volume set from the controls, per-track timing and invalid-value recovery. Results: `artifacts/preferences-verification.json`. Existing default/character-specific checks select their intended character explicitly.

## Smooth rendering and surfaces

The interface is set in Inter, bundled in `src/fonts` under the SIL Open Font License so it works offline, with calm grouped rows, keyboard focus rings, and native Windows 11 acrylic behind Settings where supported. Older systems keep solid surfaces, and reduced-motion / high-contrast preferences are respected.

**Automatic** picture quality keeps the highest character quality by default: at least 2× requested rendering, 4× MSAA where supported, 4096-pixel shadows, and a 16-million-pixel limit on the dancers' own picture. Auto never silently trades detail for speed. Easy on the computer (1×, no MSAA or shadows), High (at least 1.5×, 4× MSAA, 2048-pixel shadows) and Highest remain available and remembered. Rendering is paced at 60 FPS independently of monitor refresh. **Display → Frame rate** can match the display instead, for smoother motion on a fast monitor at a higher power cost; hidden or minimized windows draw at 4 FPS while audio capture continues, and so does a paused dancer once nothing on screen is changing. Any change wakes it at once. Recording keeps 60 FPS and films at up to twice the window's size. Text updates run at 10 Hz, zero-strength bloom skips its passes, and moving a dancer updates camera framing without reallocating render targets or writing preferences on every pointer move.

The gallery on the Dancer page changes the main dancer and Second dancer, further down, the other one; each choice is kept on its own, with music timing preserved. A failed load says so and keeps the previous dancer.

`node scripts/verify-smooth.mjs` checks automatic real loopback capture, saved-input handling, cancellation, denied/disconnected sources, dragging both dancers without target reallocations, locking, and switching between live and file playback. `node scripts/measure-runtime.mjs` records CPU/GPU/frame timing, DOM mutations, and a screenshot under `artifacts/performance/`. Measurements are specific to the local GPU and current scene.

Performers are prepared off stage. Models are shared between the lead, the backups and the marshmallow crew, motion is fitted to a skeleton joint by joint as it is first needed, and shaders, measurements and uploads are spread between frames before anyone walks on. `node scripts/benchmark.mjs` times loading, planning, frames and memory in an offscreen window, from one performer up to the full crew, the overlay and live input, and `node scripts/measure-dance.mjs` scores the dancing itself: how often steps land on the beat, how firmly poses settle and how far planted feet slide. Both run on the installed library.

`node scripts/verify-render-quality.mjs` compares Auto and Ultra pixels for Spider-Man and Grace in the studio and a 4096-pixel-wide transparent overlay, including premultiplied-alpha correctness. `node scripts/verify-overlay-characters.mjs` checks both character dropdowns, loading/failure recovery, independent persistence, studio synchronization, and uninterrupted music.
## Character workspace

Mr. Color and Ms. Color's editable models and supporting assets live in
[`assets/characters/`](assets/characters/README.md). Open `Review Characters.cmd`
or run `npm run characters:review` for the character display at
`http://127.0.0.1:4318`. It has previews, saved Keep marks, selection checkboxes,
and permanent deletion of unwanted models and their dedicated assets. See [`character-review/README.md`](character-review/README.md)
for the controls and file locations.

The current portable application is `native/publish/Afterglow.exe`. The older
September 20 builds and ZIP package were removed during the character review
cleanup; `release/` is available for future packages. The 19 kept characters
include the two editable Color models. See `artifacts/character-cleanup-report.json`
for the deleted files and cleared space.
