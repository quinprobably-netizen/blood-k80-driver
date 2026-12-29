"""Compare the two captured probe stdout lines. Does not open a device or run a probe."""
import argparse
import json
import math
from pathlib import Path
import re

METADATA = "689996824eb60f38d887027ba8996ade712a9cb0bc0f1302ac3d715219dd254b"


def unique(keys):
    obj = dict(keys)
    if len(obj) != len(keys):
        raise ValueError("duplicate field in probe result")
    return obj


def read_result(line, mode):
    if len(line) >= 4096 or len(line.splitlines()) != 1:
        raise ValueError(f"{mode} needs one bounded JSON line")
    obj = json.loads(line, object_pairs_hook=unique)
    if (not isinstance(obj, dict) or obj.get("camp") != 2 or obj.get("probe") != mode
            or obj.get("ok") is not True or obj.get("quarantined") is not False):
        raise ValueError(f"missing successful {mode} result")
    if (obj.get("halves"), obj.get("rows"), obj.get("masked")) != (18, 2432, 215):
        raise ValueError(f"{mode} fixture coverage changed")
    pairs = obj.get("relative_l2_squared")
    if not isinstance(pairs, list) or len(pairs) != 9:
        raise ValueError(f"{mode} needs nine pairs")
    for code, pair in enumerate(pairs):
        if (not isinstance(pair, list) or len(pair) != 2
                or not all(type(v) in (float, int) and 0 <= v <= 1e-8 and math.isfinite(v) for v in pair)):
            raise ValueError(f"{mode} invalid squared relative L2 for code {code}")
    if mode == "vectors-s30" and obj.get("metadata_sha256") != METADATA:
        raise ValueError("S30 metadata differs from the reviewed packing")
    digest = obj.get("output_sha256")
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError(f"{mode} needs the new binary's output digest")
    return digest


def compare(v4c, s30):
    before = read_result(v4c, "vectors")
    after = read_result(s30, "vectors-s30")
    if before != after:
        raise ValueError(f"projection outputs differ: v4c {before}, S30 {after}")
    return before


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("v4c", type=Path)
    args.add_argument("s30", type=Path)
    paths = args.parse_args()
    try:
        digest = compare(paths.v4c.read_text(), paths.s30.read_text())
    except (ValueError, OSError) as error:
        args.error(str(error))
    print(f"PASS paired projection outputs, 2432 rows, SHA-256 {digest}")
