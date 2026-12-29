"""Fake-locked driver checks for metadata beyond the two-block projection fixtures."""
import ctypes as c
from pathlib import Path
import re
import struct


def varied_scales(rows):
    scales = [0x30000000 | ((i * 0x9e3779b9 + i // 7) & 0xfffffff) for i in range(rows)]
    scales[:2] = [0x30000000, 0x3fffffff]
    scales[2:30] = [0x30000000 | (1 << bit) for bit in range(28)]
    return scales


def check_uploads(run, check, clean):
    pack = c.CDLL(str(Path("tmp/pack.so").resolve())).pack
    pack.argtypes = [c.POINTER(c.c_uint32), c.POINTER(c.c_uint32), c.c_char_p, c.POINTER(c.c_uint8), c.c_int]
    packet = Path("tmp/meta.bin").resolve()
    cubin = str(Path("s30.cubin").resolve())
    rows = 17 * 128  # 8 complete blocks per 4 KiB stage, twice, then one more.
    scales = varied_scales(rows)
    signs = [(0x89abcdef * (i + 1)) & 0xffffffff for i in range(rows // 32)]
    keep = bytes(int(i % 7 in (0, 3, 6)) for i in range(rows - 128)) + bytes(128)

    def upload(mode="metadata", mask=keep, values=scales):
        packet.write_bytes(struct.pack(f"<{len(values) + len(signs)}I", *values, *signs) + mask)
        return run([mode], "cpu", [(cubin, "/fitq.cubin"), (str(packet), "/vector")], binary="vector")

    for mask in (keep, b""):
        out = (c.c_uint8 * (17 * 480))()
        blocks = pack((c.c_uint32 * rows)(*scales), (c.c_uint32 * len(signs))(*signs), mask or None, out, 17)
        if blocks != 17:
            raise ValueError("scale30.h rejected valid test data")
        result = upload(mask=mask)
        sizes = [int(re.search(r"bytes=(\d+)", line)[1]) for line in result.calls if line.startswith("cuMemcpyHtoDAsync")]
        check("S30 metadata across 4 KiB stages", result.code == 0 and not result.err and
              result.out.strip() == bytes(out).hex() and sizes == [3840, 3840, 480, 16] and result.log[-1].endswith(clean),
              f"masked={bool(mask)}, chunks={sizes}, exit={result.code}, {result.err}")
    for why, result in (
        ("outside S30 range", upload(values=[*scales[:-1], 0x2fffffff])),
        ("mask byte", upload(mask=keep[:-1] + b"\x02")),
        ("mask length", upload(mask=keep[:-1])),
        ("formats differ", upload("foreign-metadata")),
        ("formats differ", upload("foreign-streams")),
        ("formats differ", upload("foreign-projection")),
    ):
        check("S30 refusal before transfer", result.code == 3 and why in result.err and not result.out
              and not any(line.startswith(("cuMemcpy", "cuLaunchKernel")) for line in result.calls)
              and result.log[-1].endswith(clean), f"{why}: exit={result.code}, {result.err}")
