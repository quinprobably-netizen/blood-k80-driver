"""Only the separate lab executable may repeat addresses."""
import importlib.util
from pathlib import Path
import re
import struct

spec = importlib.util.spec_from_file_location("lab", Path(__file__).with_name("persistent.py"))
lab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lab)

want = struct.pack("<257f", *(10000 + i + 0.25*(((i*31+91+128) % 256)-128) for i in range(257)))
counts = []
for mode in ("rewrite", "rebind"):
    p, c = lab.call(mode, lab.CARD)
    assert p.stdout == want and c[3] == 2, (mode, c, p.stdout[:24])
    address = re.findall(rb"launch die=0 code=(\d+) out=(\d+) lanes=257", p.stderr)
    assert len(address) == 2 and address[0] == address[1]
    counts.append(c[0])
    for stage in ("early", "late", "trap", "foreign"):
        _, bad = lab.call(mode, lab.CARD, status=1, FAKE_DRM_STAGE=stage, FAKE_DRM_AT="1")
        assert bad[3:] == (2, 1, 1, 9, 9, 8), (stage, bad)
    lab.call(mode, lab.CARD, status=1, FAKE_DRM_FAULT=f"{c[0]-1}:errno:5")
assert counts[1] > counts[0]
print("isolated lab: repeated addresses with original or replacement buffers, exact second output, faults on second use rejected")
