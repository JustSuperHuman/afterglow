# Asset layout

All media lives here. Git keeps only Chibi's 0.53 MiB dance-ready GLB and preview,
the TVBOO demo song, the ten dance styles with their card pictures, and the earlier
shared choreography with its provenance.
The 62-motion bundle (50 Mixamo takes, twelve captured dances) contains animation
tracks and rest-pose data, not additional character meshes or textures. See [ASSETS.md](../ASSETS.md) for source credits.

| Folder | Contents | Git |
| --- | --- | --- |
| `public/models/` | Runtime GLBs, FBX import sources, `thumbs/` and `discover/` previews | Chibi and its preview only |
| `public/audio/` | Demo M4A recordings | `0ociyIXY5cA.m4a` only |
| `public/motions/` | Keyed dance styles (`styles.json.gz`), captured dances (`captured.bin.gz`, packed from `library.json.gz`) and source metadata | Required runtime data |
| `public/dances/` | Moving pictures on the dance style cards | Required runtime data |
| `dances/` | Editable Blender file per dance style, rebuilt by `scripts/dances/` | Ignored |
| `MP3s/` | Your writable desktop music library | Ignored |
| `reference/` | Source downloads, Blender projects, textures, original motion JSON, research | Ignored |

`npm ci` and `npm start` work with the tracked assets alone. A fresh clone defaults
to Chibi and offers one demo. The full local collection defaults to Spider-Man
unless a saved installed performer is selected. Missing optional models and demos
are omitted from the menus; missing preview images use a neutral placeholder.

To restore the full library, copy the ignored assets into the same paths and
rebuild with `npm run build` or `npm start`. Existing character IDs and GLB names
remain unchanged. Vite development reloads when asset files are added or removed.
Use Import character for models outside the curated catalog.

Portable packaging includes the installed runtime collection from `public/` in
the built app, excludes source/reference assets, and copies `MP3s/` beside the
executable so it stays writable. Git ignores do not limit what is packaged.

The dance styles are rebuilt with `scripts/dances/` (see the main README).
`node scripts/bundle-motions.mjs` re-exports a built app's loaded copy of the earlier library
without meshes, preserving each clip's original rest space. Original editable
motion JSON and source rigs remain under ignored `reference/motions/` and
`public/models/`; changing those inputs alone does not change the runtime bundle.
