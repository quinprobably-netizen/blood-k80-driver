"""Bit-for-bit checks of full matrices and padding across both render nodes."""
import importlib.util
from pathlib import Path
import struct

spec = importlib.util.spec_from_file_location("native", Path(__file__).with_name("persistent.py"))
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)
# k80/layout.blood edge_layout. Bounds are half-open word offsets inside one row.
SPANS = {
    "router": ((0, 640), (640, 1280)),
    "mixer": ((0, 3072), (4608, 7680)),
    "experts": ((0, 3840), (3840, 7680)),
    "attention0": ((0, 3840), (3840, 4608)),
    "attention1": ((3072, 3840), (3840, 7680)),
    "dense": ((0, 3072), (6144, 9216)),
    "shared": ((0, 4608), (4608, 9216)),
}


def case(edge, rows):
    pitch = 1280 if edge == "router" else (9216 if rows > 1 or edge in ("dense", "shared") else 7680)
    n = pitch * rows
    matrices = [bytearray(struct.pack(f"<{n}f", *range(k*n, (k+1)*n))) for k in range(2)]
    data = b"".join(matrices)
    for i in range(rows):
        for side, (a, b) in enumerate(SPANS[edge]):
            where = slice(4*(pitch*i+a), 4*(pitch*i+b))
            matrices[1-side][where] = matrices[side][where]
    args = ("exchange", native.CARD, native.PEER, edge, rows)
    p, counts = native.call(*args, data=data)
    assert p.stdout == b"".join(matrices), (edge, rows)
    assert not counts[3]  # copy only, no PGRAPH
    if rows == 1:
        for damaged in (data[:-1], data + b"\0"):
            assert native.call(*args, data=damaged, status=2)[1][0] == 0
        for side, (first, _) in enumerate(SPANS[edge]):
            pos = 4 * (n * side + first)
            bad = data[:pos] + struct.pack("<f", float("nan")) + data[pos+4:]
            assert native.call(*args, data=bad, status=2)[1][0] == 0
        for index in (counts[0]//2, counts[0]-1):
            native.call(*args, data=data, status=1, FAKE_DRM_FAULT=f"{index}:errno:5")


for edge in SPANS:
    for rows in (1, 2, 64):
        case(edge, rows)
for edge, count in (("missing", 1), ("router", 0), ("mixer", 65), ("attention0", "01")):
    assert native.call("exchange", native.CARD, native.PEER, edge, count, status=2)[1][0] == 0
print("exchange: six layouts, both attention owners, 1/2/64 rows, complete peer matrices and padding checked")
native.sweep("dual", "dequant", 640, 5)
print("router: ten alternating 640-lane launches with peer feedback verified")


def paired():
    for name in ("offset", "unsigned_weight"):
        args = ("pair", native.CARD, native.PEER, name, 3)
        data, want = bytearray(), bytearray()
        for side in range(6):
            x = [native.fp(1.0 + i/53 + side) for i in range(640)]
            q = bytes((side*79 + 23*i) % 256 for i in range(640))
            data.extend(struct.pack("<641f", 0.25, *x) + q)
            want.extend(struct.pack("<640f", *native.evaluate(name, q, 0.25, x)))
        p, c = native.call(*args, data=data)
        assert p.stdout == want and c[3] == 6
        assert native.call(*args, data=data[:-1], status=2)[1][0] == 0
        assert native.call(*args, data=data, status=1, FAKE_DRM_STAGE="late", FAKE_DRM_AT="5")[1][3] == 6
        assert native.call(*args, data=data, status=1, FAKE_DRM_FAULT=f"{c[0]-1}:errno:5")[1][3] == 6
    print("pair: caller-supplied 640-lane frames on both dies, router exchange and final peer failure checked")


paired()
