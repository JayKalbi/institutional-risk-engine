import json
import hashlib
from phase2.schemas.models import stable_hash

def get_manifest_hash(manifest_path: str) -> str:
    with open(manifest_path, 'r') as f:
        data = json.load(f)
    # Exclude timestamp which changes
    if "timestamp" in data:
        del data["timestamp"]
    return stable_hash(data)

def append_jsonl(path: str, obj: dict):
    with open(path, 'a') as f:
        f.write(json.dumps(obj) + '\n')
