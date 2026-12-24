"""Generate/resume raised-arm multiview donors without repeating paid jobs."""
import json
import sys
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/color-arms-up-v2"
sys.path.insert(0, str(ROOT / "assets/characters/mr-color/scripts"))
import tripo

state_file = OUT / "tripo-state.json"
state = json.loads(state_file.read_text()) if state_file.exists() else {}


def save():
    temporary = state_file.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2))
    temporary.replace(state_file)


for character in ["mr-color", "ms-color"]:
    entry = state.setdefault(character, {})
    for view in ["front", "back", "right"]:
        if view + "_token" not in entry:
            entry[view + "_token"] = tripo.upload(OUT / character / (view + ".png"))
            save()
    if "task_id" not in entry:
        entry["payload"] = {
            "inputs": [{view: entry[view + "_token"]} for view in ["front", "back", "right"]],
            "model": "v3.1-20260211", "texture": False, "pbr": False,
            "geometry_quality": "detailed", "face_limit": 200000,
            "auto_size": True, "model_seed": 4096, "export_uv": False,
        }
        entry["task_id"] = tripo.create("generation/multiview-to-model", entry["payload"])
        save()
        print("ARMS_UP_SUBMITTED", character, entry["task_id"], flush=True)

for character, entry in state.items():
    if entry.get("downloaded"):
        continue
    result = tripo.wait(entry["task_id"], log=lambda value: print(value, flush=True))
    entry["result"] = result
    save()
    if result.get("status") != "success":
        raise RuntimeError(f"{character}: {result}")
    url = result["output"]["model_url"]
    target = OUT / character / ("tripo-arms-up" + Path(urlsplit(url).path).suffix)
    tripo.download(url, target)
    entry.update(file=str(target), downloaded=True)
    save()
    print("ARMS_UP_READY", character, str(target), flush=True)
