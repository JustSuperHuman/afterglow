# Afterglow native migration — acceptance record

The native implementation lives in `native/`. Original Electron source, media and preferences are preserved. Target: .NET 10, WinUI 3, Direct3D 11, DirectComposition and WASAPI.

## Implemented

- WinUI Studio: Track/Live selection, native pickers, waveform/phrase/drop timeline, timing correction, search, favorites, credits/discoveries, music folders, model/motion import and full screen.
- All 28 installed characters, skinned GLB rendering, native FBX conversion, material metadata, eye/hair shadow handling, embedded idle clips, shared retargeting, custom dances and reset.
- Offline and causal live analysis, loopback/selectable WASAPI sources, play/pause/seek, volume, loop and visual sync.
- Choreography, quaternion transitions, original routines, foot planting, beat accents, deterministic hair follow-through, backup entrances/unison/finale and seven marshmallows with all nine gag families.
- Ten original world shaders, musical show schedule, OKLab palette journey, layers, rings, particles, shockwaves, fans, comets, trails, bloom and CRT/VHS.
- Original five bloom levels and radius-.5 weights, build/drop lighting, six-beat release and luminous desktop alpha. Full effects, soft bursts and dancer-only remain separate from clean interaction mode.
- Two desktop casts sharing the GPU and musical clock, separate characters, saved sizes/positions, drag/scroll/corner resize, effect staggering and tray recovery.
- Rounded edge controller with dark gradient, lavender accents, animated collapse, dock selection and grip dragging to any monitor edge. Clean mode passes clicks through dancers while the controller remains interactive. No Escape interception.
- Frame-by-frame MP4/WebM export with audio, resolution/FPS selection, progress and cancellation cleanup.
- Portable deployment with native runtimes, media tools and assets. Explicit PRI/XBF publishing fixes missing WinUI resources in unpackaged output: https://github.com/microsoft/WindowsAppSDK/issues/6720

## Verification

| Check | Evidence |
| --- | --- |
| Build | Release App and Checks build successfully. Remaining warnings concern deprecated SharpGLTF accessors and interop annotations. |
| Models | All 28 installed characters retarget all 50 shared motions with finite poses. |
| Imports | Three original FBXs convert, retarget and persist; embedded animations survive; custom single-clip choreography runs. |
| Offline music | Silence and 100/128 BPM tracks match original tempo, phase, drops and sampled energy. |
| Live music | 73 original streaming checkpoints match; real WASAPI loopback publishes frames. |
| Playback | Native WASAPI play/pause/seek/resume pass after FFmpeg decode (muted). |
| Music and character library | Portable build includes Kesha and Star Monster from the original MP3s folder; all five tracks have readable names. Actual WinUI dialogs captured, title search and stable refresh selection pass, all 28 thumbnails decode, and Kesha's complete 245.42-second recording passes muted playback. Player retains demo titles. `artifacts/published-library-diagnostics/result.json`. |
| Choreography | Repeated seeking reconstructs the same pose; 79 segments and full routines checked. |
| Show / marshmallows | 1,133 original checkpoints match crew placements, routine timing and worlds; 27 gags cover all nine families. |
| Complete cast | Lead, two backups and seven marshmallows rendered at entrances, group routines and finale; disabling removes resources. `artifacts/ensemble`. |
| Explosions | Full/soft/dancer presets, six-beat release, transparent glow and bloom-off rendering pass. `artifacts/effects`. |
| Dock geometry | 480 cases cover four edges, 100–200% DPI, negative origins and portrait work areas. |
| App lifecycle | Two overlays created/disposed; four expanded/collapsed controller layouts captured; clean toggled and size changed while clean. `artifacts/duo-diagnostics/result.json`. |
| Portable launch | Published app launched with bundled assets/runtimes; two independent dancers and all four controller edges passed; closing the controller removed both overlays. `artifacts/final-diagnostics/result.json`. All 624 build-output files matched the package by SHA-256. |
| Video | MP4/WebM each contain 24 frames plus audio; cancellation leaves no partial output. |

Run from this directory: `dotnet run --project Afterglow.Checks -c Release -- --analysis`, or `--live`, `--models`, `--imports`, `--transport`, `--choreography`, `--show`, `--ensemble`, `--effects`, `--dock`, `--gpu`, `--capture`, `--export`. Generate original fixtures with `node export-fixtures.mjs` and `node export-show-fixtures.mjs`.

## Remaining acceptance limits

The desktop automation bridge returned “native pipe unavailable” twice. Native window lifecycle and UI capture succeeded, but actual controller dragging across monitors, click-through against another app, keyboard access, DPI switching and picker interaction remain unverified. RenderTargetBitmap excludes the SwapChainPanel; separate GPU readback verifies the stage.

No equivalent-quality speedup versus the original has been established. Auto caps large surfaces at four million render pixels with 2× MSAA and 2048 shadows; Ultra retains full supersampling. Hidden Studio rendering stops during desktop mode. RTX 4090 lifecycle diagnostics reported approximately 60 FPS; that is not a comparative benchmark.

Native settings use a separate `%LOCALAPPDATA%/Afterglow.Native` profile. Existing Electron localStorage is not automatically migrated. Keep the original app available until interactive and visual acceptance is complete; do not call the migration fully verified from build and diagnostic results alone.
