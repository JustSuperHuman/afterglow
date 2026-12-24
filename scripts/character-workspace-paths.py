"""Resolve the copied build scripts' original paths inside the new workspace."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAPPINGS = (
    ('C:/Users/james/AppData/Local/Temp/claude/f--X-Followers/mrcolor-work', 'work/mr-color'),
    ('C:/Users/james/AppData/Local/Temp/claude/f--X-Followers/mscolor-work', 'work/ms-color'),
    ('F:/X-Followers/mrcolor-tripo', 'mr-color'),
    ('F:/X-Followers/mscolor/b', 'ms-color'),
    ('F:/X-Followers/mscolor', 'ms-color'),
    ('F:/X-Followers/mrcolor', 'shared/mr-color-v1'),
    ('F:/X-Followers/hugh-squat', 'shared/production-rig'),
    ('F:/X-Followers/dan-ref', 'shared/dan-ref'),
    ('F:/X-Followers/hugh-teach/remotion', 'shared/remotion'),
    ('F:/X-Followers/hugh-teach', 'exports'),
    ('F:/justsuperhuman.com/public/brand', 'shared/brand'),
)


def legacy_path(value):
    normalized = str(value).replace('\\', '/')
    for old, new in MAPPINGS:
        if normalized.lower() == old.lower() or normalized.lower().startswith(old.lower() + '/'):
            return (ROOT / new / normalized[len(old):].lstrip('/')).as_posix()
    return normalized
