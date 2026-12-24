# Afterglow Native

Native Windows music visualizer: .NET 10, WinUI 3, Direct3D 11, DirectComposition and WASAPI. No browser runtime is used to render the show.

## Run

Open `publish/Afterglow.exe` after running `./Publish-Native.ps1`. The portable folder includes the .NET/Windows App SDK runtimes, character library, shared dance libraries, demo audio and FFmpeg. Keep these folders beside the executable. Publishing also copies the original `assets/MP3s` library (including Kesha and Star Monster) into the portable app's `MP3s` folder. Add more songs there or choose **Music library → Add folder**. `-SkipAssets` leaves existing music and assets unchanged.

For development: `dotnet build Afterglow.App -c Release`. The pinned .NET SDK is in `global.json`; native development requires Windows x64 and the Windows SDK. Build metadata scripts run with Node only when regenerating catalog, shader or verification fixtures.

## Desktop controller

In Studio's viewer, scroll the wheel to zoom toward the pointer and hold the
middle mouse button while dragging to pan. Manual inspection holds the
current camera angle; **Reset view** restores the full dancer and the selected
camera mode. This view is independent of desktop dancers and video exports.

Choose **Output → Dance on desktop**. A small rounded controller appears at the screen edge. Tap its collapse button to leave only the star tab. Tap the tab to expand it. Drag the AFTERGLOW grip (or the collapsed tab) to another edge or monitor; the dock menu also offers all four edges.

- **Clean mode** makes every dancer ignore mouse clicks. The controller remains clickable; use it to return to Arrange mode. No Escape key is required or intercepted.
- The size slider works in both modes. Select **All dancers**, or choose a dancer to resize independently.
- In Arrange mode, drag a dancer to move it, scroll to resize it, or drag its lower-right corner.
- The dock menu can add a second performer. Select its character in Studio's Output panel. Light bursts can be staggered by two beats.
- Open Studio returns to the main window. The X button ends desktop mode and removes both overlays. Ctrl+Alt+A and the tray menu also recover Studio.

## Music and cast

Compatible faces blink automatically with irregular timing, occasional double
blinks, and small held glances. Mr. Color, Ms. Color, Vixen, Grace and Debbie
have blinking and smile controls. Smiles grow, hold briefly and relax at
irregular intervals, with a gentle cheek lift; the Color dancers also ease
their brows. Facial motion follows song time in Studio,
desktop mode, the second dancer, backups and video export. Each dancer has
its own timing; pausing or seeking reconstructs the same expression. Masks
and models without facial controls retain their authored faces.
`dotnet run --project Afterglow.Checks -c Release -- --faces` checks timing,
GPU deformation, lid closure, clone isolation and repeatable seeks, and writes
close-up native renders to `artifacts/faces/`.
`dotnet run --project Afterglow.Checks -c Release -- --viewer` checks cursor
anchoring, pan direction, DPI scaling, zoom limits, reset and view isolation.

Mr. Color and Ms. Color are included as selectable dancers when their local GLBs
are installed. Mr. Color uses the original October 7 dressed v2 in
`assets/characters/mr-color/model/mrcolor_v2_acc.blend`, restored before the later
lat, armpit and arm-enlargement edits. Its upper-body geometry exactly matches
the earliest dressed v2 and the `pre-lats` backup. Ms. Color uses the October 15
production model from `F:\Color-Models`. Both have T-pose body/finger rigs and
embedded PBR textures. Mr. Color's 42 rigid chain links and pendant use gravity, damping,
attachment/length constraints and collision spheres fitted to his sculpt.
The simulation reconstructs a fixed pose history for repeatable pause, seek and
video export, including the second dancer and backup dancers.

The Color export aligns wrists from palm/knuckle landmarks, straightens the
neutral fingers, faces the feet forward, and preserves CC4 elbow/knee share
joints and forearm twist joints. Native skinning drives these joints to retain
limb volume. Floor contacts sample actual skinned heel/toe surfaces, with one
anchor per stance, rather than treating the elevated ankle joint as the sole.
Anatomy reshaping is disabled by default. Mr. Color's restored export preserves
the original sculpt; the optional `--repair-underarms` experiment is excluded.

Regenerate with Blender 5.2, automatic scripts disabled. From the project root,
run `blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python scripts/prepare-color-dancers.py -- --character mr-color --no-repair-underarms`
for the restored Mr. Color. Add `--source-root F:/Color-Models --character ms-color`
to the same command instead for Ms. Color. Then run `node export-catalog.mjs`
and `./Publish-Native.ps1` from `native/`.
`dotnet run --project Afterglow.Checks -c Release -- --color-dancers` checks both
characters against all 50 dances and writes native renders and physics results
to `artifacts/color-dancers/`. Set `AFTERGLOW_ASSETS` to the source asset folder
when checking freshly exported models before publication.
The checks compare wrist bend and finger curl with 25 source poses per dance,
measure 600 frames of sole contact, and reconstruct paused and sought poses.
`--color-rig <label>` writes body, hand, arm and foot close-ups in neutral, dance,
listening and overhead poses. `scripts/inspect-color-sources.py` produces a
same-camera clay comparison of older and current Blender files without editing
them.
The source models' documented underarm skin folds remain visible in extreme
raised-arm poses. Blender-only muscle-highlight controls and particle strands
remain in the editable sources.

Track mode opens MP3, M4A, WAV, FLAC, OGG, AAC or WebM audio. The music library shows and searches the original demo song titles, uses filenames for other music, and refreshes configured folders while keeping the selection. Character previews load PNG/JPEG thumbnails from the portable asset library. Live mode captures system audio or a selected WASAPI input. Imported animated GLB/glTF/FBX characters and dances are stored locally. Character sources, favorites and the discovery catalog are available in Studio.

Backup dancers enter after the third drop. Marshmallow mode adds the seven-member crew, entrances/exits, group dances and playful routines. The finale includes the backup high-five sequence. Full stage effects, soft bursts and dancer-only desktop looks are separate from clean interaction mode.

Shortcuts: Space plays/pauses, D marks a drop, Shift+D removes the latest drop, N resets the live song, F11 toggles full screen. Shift-click a track's timeline to add/remove a nearby drop. Editing text does not trigger music shortcuts.

Export MP4 or WebM with original audio. Frames are rendered at exact times; export speed does not change playback speed. Cancelling removes the partial video. Native settings, imported models/dances, favorites and timing overrides are in `%LOCALAPPDATA%/Afterglow.Native`, independently of the original app's profile.

## Verification

Run from this directory: `dotnet run --project Afterglow.Checks -c Release -- --analysis` (or `--live`, `--models`, `--imports`, `--choreography`, `--show`, `--ensemble`, `--effects`, `--dock`, `--gpu`, `--capture`, `--export`). Generate original fixtures with `node export-fixtures.mjs` and `node export-show-fixtures.mjs` first. Diagnostic app launches use `--diagnostics` plus isolated `AFTERGLOW_NATIVE_DATA` and `AFTERGLOW_DIAGNOSTICS` directories.

Automated render readback and native window lifecycle diagnostics have passed. Physical mouse/keyboard interaction, multi-monitor dragging on the desktop, and equivalent-quality benchmarks against the original remain unverified because the desktop automation bridge was unavailable. The migration acceptance record is in `MIGRATION.md`.

`--counted` holds the native planner to the original's routine windows for the captured dances (exact half, single and double rates, phrase resumption); regenerate its fixture with `node export-counted-fixtures.mjs` after changing the planner or the motion library.

Library checks: `dotnet run --project Afterglow.Checks -c Release -- --library` verifies song names, title search, folder deduplication and thumbnail paths. Launch with `--library-diagnostics` and isolated diagnostic/profile folders to capture the real library dialogs, decode every preview, check refresh/search, and verify muted Kesha playback and player titles. Use the published executable without an `AFTERGLOW_ASSETS` override to check the portable contents.

Asset attribution is in `ASSETS.md`. Bundled characters retain their original rights and terms. The FFmpeg binary's license is in `tools/FFmpeg-LICENSE.txt`. Dependencies include Windows App SDK, Vortice.Windows, SharpGLTF, NAudio, StbImageSharp and AssimpNetter/Assimp.
