"""Pack the reviewed words without any floating point conversion or host reorder."""
from pathlib import Path
import struct

NAMES = ("fq1p5", "fq1p75", "fq2", "fq2p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6")


def pack(read, folder):
    buf = bytearray()
    for code, name in enumerate(NAMES):
        m, data = read(folder / (name + ".txt"))
        rows = [int(m[f"d{i}.rows"]) for i in (0, 1)]
        masked = int(m["masked"])
        if (int(m["code"]) != code or m["name"] != name or float(m["tolerance_l2"]) != 1e-4
                or sum(rows) != int(m["n_out"]) or len(data["mask"]) != masked * sum(rows)):
            raise ValueError(f"Inconsistent vector metadata for {name}")
        buf.extend(struct.pack("<5I", code, int(m["n_in"]), *rows, masked))
        for key in ("x", "scales", "input_signs", "output_signs", "d0.stored", "d1.stored",
                    "d0.upload", "d1.upload", "d0.y", "d1.y"):
            buf.extend(struct.pack(f"<{len(data[key])}I", *data[key]))
        buf.extend(bytes(data["mask"]))
    return bytes(buf)
