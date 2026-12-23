"""Read all safetensors headers, including any keys absent from the index."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import struct
import sys

folder = Path(sys.argv[1])
index = next(folder.glob("*.safetensors.index.json"))
entries = json.loads(index.read_bytes())["weight_map"]
files = sorted(folder.glob("*.safetensors"))
found = {}
counts = Counter()
duplicates = []
layers = {}
header_hashes = []
for file in files:
    with file.open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        if not 2 <= size <= 100_000_000:
            raise ValueError(f"Invalid header size in {file}")
        header = f.read(size)
    header_hashes.append(hashlib.sha256(header).hexdigest())
    for key, tensor in json.loads(header).items():
        if key == "__metadata__":
            continue
        if key in found:
            duplicates.append(key)
        found[key] = file.name
        match = re.search(r"layers\.(\d+)\.mlp\.gate\.(.+)$", key)
        if match:
            name = match[2]
            counts[(name, tensor["dtype"], str(tensor["shape"]))] += 1
            layers.setdefault(name, []).append(int(match[1]))
print(json.dumps(dict(files=len(files), index_keys=len(entries), actual_keys=len(found),
    missing_or_wrong_file=sum(found.get(k) != v for k, v in entries.items()),
    duplicate_count=len(duplicates), unindexed_count=len(found.keys() - entries.keys()),
    unindexed_examples=sorted(found.keys() - entries.keys())[:5],
    gate={" ".join(k):v for k,v in counts.items()},
    expert_bias_like=[k for k in found if ("expert_bias" in k or "e_score_correction" in k)][:4],
    header_hashes=header_hashes, layers={k:sorted(v) for k,v in layers.items()}), indent=2))
