"""Copy the Color characters and their editable dependencies into this workspace."""
from pathlib import Path
import ast
import hashlib
import io
import json
import shutil
import sys
import tokenize

PROJECT = Path(__file__).resolve().parents[1]
DEST = PROJECT / 'assets' / 'characters'
SOURCE = Path('F:/X-Followers')
records = []


def copy_tree(source, destination, skip=()):
    source, destination = Path(source), Path(destination)
    for item in sorted(source.rglob('*')) if source.is_dir() else [source]:
        if not item.is_file():
            continue
        rel = item.relative_to(source) if source.is_dir() else Path(item.name)
        if any(part in {'__pycache__', 'node_modules', '.git'} for part in rel.parts):
            continue
        if item.suffix in {'.pyc', '.log', '.blend1', '.blend2'} or 'tokens_' in item.name:
            continue
        if item.name.startswith('.env') or any(rel.as_posix() == p or rel.as_posix().startswith(p + '/') for p in skip):
            continue
        target = destination / rel if source.is_dir() else destination
        if target.exists():
            raise RuntimeError(f'Refusing to overwrite {target}')
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item, target)
        before = hashlib.file_digest(item.open('rb'), 'sha256').hexdigest()
        after = hashlib.file_digest(target.open('rb'), 'sha256').hexdigest()
        if before != after:
            raise RuntimeError(f'Copy differs: {target}')
        records.append({'source': str(item), 'destination': target.relative_to(DEST).as_posix(),
                        'bytes': item.stat().st_size, 'sha256': after})


def relocate_script(filename):
    text = filename.read_text(encoding='utf-8-sig')
    tokens = []
    changed = False
    prefixes = ('F:/X-Followers/', 'F:/justsuperhuman.com/public/brand',
                'C:/Users/james/AppData/Local/Temp/claude/f--X-Followers/mrcolor-work',
                'C:/Users/james/AppData/Local/Temp/claude/f--X-Followers/mscolor-work')
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        wrapped = len(tokens) > 1 and tokens[-2].string == '_workspace_path' and tokens[-1].string == '('
        if token.type == tokenize.STRING and not wrapped:
            try:
                value = ast.literal_eval(token.string)
            except (SyntaxError, ValueError):
                value = None
                try:
                    expression = ast.parse(token.string, mode='eval').body
                    if isinstance(expression, ast.JoinedStr) and expression.values and isinstance(expression.values[0], ast.Constant):
                        prefix = expression.values[0].value
                        if isinstance(prefix, str) and prefix.startswith(prefixes):
                            token = token._replace(string='_workspace_path(' + token.string + ')')
                            changed = True
                except SyntaxError:
                    pass
            if isinstance(value, str) and value.replace('\\', '/').startswith(prefixes):
                # Keep string-replacement templates in the derivation scripts intact.
                if filename.name in {'derive.py', 'derive_showcase.py'}:
                    continue
                token = token._replace(string='_workspace_path(' + repr(value) + ')')
                changed = True
        tokens.append(token)
    if not changed:
        return
    text = tokenize.untokenize(tokens)
    tree = ast.parse(text)
    line = 0
    for index, node in enumerate(tree.body):
        if index == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            line = node.end_lineno
        elif isinstance(node, ast.ImportFrom) and node.module == '__future__':
            line = node.end_lineno
        else:
            break
    bootstrap = [
        'from pathlib import Path as _WorkspacePath\n',
        'import sys as _workspace_sys\n',
        '_workspace_root = next(p for p in _WorkspacePath(__file__).resolve().parents if (p / "workspace.json").is_file())\n',
        '_workspace_sys.path.insert(0, str(_workspace_root / "shared"))\n',
        'from workspace_paths import legacy_path as _workspace_path\n',
    ]
    lines = text.splitlines(keepends=True)
    if 'from workspace_paths import legacy_path as _workspace_path' not in text:
        lines[line:line] = ['\n', *bootstrap, '\n']
    result = ''.join(lines)
    ast.parse(result, filename=str(filename))
    filename.write_text(result, encoding='utf-8')


def relocate_json():
    sys.path.insert(0, str(DEST / 'shared'))
    from workspace_paths import legacy_path
    def visit(value):
        if isinstance(value, dict):
            return {key: visit(item) for key, item in value.items()}
        if isinstance(value, list):
            return [visit(item) for item in value]
        return legacy_path(value) if isinstance(value, str) else value
    for filename in DEST.rglob('*.json'):
        if filename.name in {'import-manifest.json', 'relocation-report.json', 'workspace.json'}:
            continue
        content = json.loads(filename.read_text(encoding='utf-8-sig'))
        updated = visit(content)
        if content != updated:
            filename.write_text(json.dumps(updated, indent=2) + '\n', encoding='utf-8')


def organize_versions():
    moves = {
        'mr-color/model/mrcolor_tripo.blend': 'mr-color/archive/models/mrcolor_tripo.blend',
        **{f'ms-color/model/{name}.blend': f'ms-color/archive/models/{name}.blend'
           for name in ('mscolor_final_backup', 'mscolor_head1', 'mscolor_noeyes')},
        **{f'ms-color/scripts/{name}.py': f'ms-color/scripts/archive/{name}.py'
           for name in ('derive', 'derive_showcase')},
    }
    for old, new in moves.items():
        source, target = DEST / old, DEST / new
        if source.exists():
            if target.exists():
                raise RuntimeError(f'Refusing to overwrite {target}')
            target.parent.mkdir(parents=True, exist_ok=True)
            source.rename(target)


if __name__ == '__main__':
    if (DEST / 'workspace.json').exists():
        raise SystemExit('The characters are already imported. Refusing to overwrite working files.')
    copy_tree(PROJECT / 'scripts/character-workspace-paths.py', DEST / 'shared/workspace_paths.py')
    # Current builds, including sculpt inputs, textures, artwork and build scripts.
    copy_tree(SOURCE / 'mrcolor-tripo', DEST / 'mr-color', skip=('cable/work', 'reel/frames', 'views/tokens_draft.json'))
    copy_tree(SOURCE / 'mscolor/b', DEST / 'ms-color')
    copy_tree(SOURCE / 'mscolor/scripts', DEST / 'ms-color/scripts')
    copy_tree(SOURCE / 'mscolor/refs', DEST / 'ms-color/refs')
    copy_tree(SOURCE / 'mscolor/README.md', DEST / 'ms-color/source-notes.md')
    copy_tree(SOURCE / 'mrcolor-tripo/README.md', DEST / 'mr-color/source-notes.md')
    # Shared rig, skin maps, reference head/hair, and video compositions.
    for folder in ('tex/out4k', 'tt', 'remotion_data_backup', 'scripts'):
        copy_tree(SOURCE / 'mrcolor' / folder, DEST / 'shared/mr-color-v1' / folder)
    for name in ('mc_model.blend', 'mc_model_tex.blend', 'rest_params.json', 'cam_orbit.json'):
        copy_tree(SOURCE / 'mrcolor' / name, DEST / 'shared/mr-color-v1' / name)
    copy_tree(SOURCE / 'hugh-squat/scripts', DEST / 'shared/production-rig/scripts')
    copy_tree(SOURCE / 'hugh-squat/models/v4/tex', DEST / 'shared/production-rig/models/v4/tex')
    for name in ('models/v4/dan_base.blend', 'models/hugh-v3.blend', 'work/v4/dan_joints.json'):
        copy_tree(SOURCE / 'hugh-squat' / name, DEST / 'shared/production-rig' / name)
    copy_tree(SOURCE / 'dan-ref/Dan.blend', DEST / 'shared/dan-ref/Dan.blend')
    copy_tree(SOURCE / 'dan-ref/textures', DEST / 'shared/dan-ref/textures')
    copy_tree(SOURCE / 'hugh-teach/remotion', DEST / 'shared/remotion', skip=('out',))
    for name in ('justgains-mark.svg', 'justgains-wordmark.svg'):
        copy_tree(Path('F:/justsuperhuman.com/public/brand') / name, DEST / 'shared/brand' / name)
    # Finished videos help review the models; existing sources are left in place.
    for item in (SOURCE / 'hugh-teach').glob('*Color*.mp4'):
        copy_tree(item, DEST / 'exports' / item.name)
    (DEST / 'workspace.json').write_text(json.dumps({'version': 1, 'source': str(SOURCE), 'models': {
        'mr-color': 'mr-color/model/mrcolor_v2_acc.blend',
        'mr-color-base': 'mr-color/model/mrcolor_v2.blend',
        'ms-color': 'ms-color/model/mscolor.blend'}}, indent=2) + '\n', encoding='utf-8')
    for folder in ('mr-color', 'ms-color', 'shared/production-rig/scripts', 'shared/mr-color-v1/scripts'):
        for filename in (DEST / folder).rglob('*.py'):
            relocate_script(filename)
    relocate_json()
    organize_versions()
    # Original notes remain available beside the new, shorter workspace instructions.
    (DEST / 'import-manifest.json').write_text(json.dumps(records, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'copiedFiles': len(records), 'copiedGiB': round(sum(r['bytes'] for r in records) / 2**30, 2), 'destination': str(DEST)}))
