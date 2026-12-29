"""Compare the pinned v4c and S30 PTX on both halves of each reviewed input."""
import ctypes as c
import hashlib
import math
from pathlib import Path
import runpy
import struct


class Region(c.Structure):
    _fields_ = [("address", c.c_uint64), ("data", c.c_void_p), ("size", c.c_uint64), ("access", c.c_uint32)]


def words(array):
    return (c.c_uint32 * len(array))(*array)


def run(lib, program, name, cols, rows, warps, tensors):
    scratch = words([0x7fc0dead] * (cols + 128))
    y = words([0x7fc0dead] * rows)
    why = c.create_string_buffer(512)
    for op, grid, split, shared, write in (("input", cols // 128, 1, 0, 7),
                                          ("project_" + name, rows // 128, warps, warps * 512, 6)):
        # Match the Blood ten-slot launch exactly, including the null y on rotation.
        args, regions = [], []
        for i, buf in enumerate([*tensors, y if write == 6 else None, scratch]):
            addr = (i + 1) << 33 if buf is not None else 0
            args.append(addr)
            if addr:
                regions.append(Region(addr, c.addressof(buf), c.sizeof(buf), 3 if i == write else 1))
        handle, prefix = program
        entry = (prefix + op).encode()
        shape = words([grid, 1, 1, 32, split, 1, shared])
        code = lib.sim_launch(handle, entry, shape, (c.c_uint64 * 10)(*args, rows, cols), 10,
                              (Region * len(regions))(*regions), len(regions), 0, grid, 1,
                              (c.c_uint64 * 2)(), why, len(why))
        if code:
            raise ValueError((entry, why.value.decode()))
    return bytes(y), bytes(scratch)


def compare(names, read):
    lib = c.CDLL(str(Path('tmp/sim.so').resolve()))
    u32p, u64p, u8p = (c.POINTER(t) for t in (c.c_uint32, c.c_uint64, c.c_uint8))
    lib.sim_open.argtypes = [c.c_char_p, c.c_char_p, c.c_int]
    lib.sim_open.restype = c.c_void_p
    lib.sim_launch.argtypes = [c.c_void_p, c.c_char_p, u32p, u64p, c.c_int, c.POINTER(Region), c.c_int,
                               c.c_uint32, c.c_uint32, c.c_uint32, u64p, c.c_char_p, c.c_int]
    lib.pack.argtypes = [u32p, u32p, u8p, u8p, c.c_int]
    varied_scales = runpy.run_path("pressure.py")["varied_scales"]
    why = c.create_string_buffer(512)
    programs = []
    for path, prefix in ((b"v4c.ptx", "fitq_"), (b"s30.ptx", "fitq_s30_")):
        handle = lib.sim_open(path, why, len(why))
        if not handle:
            raise ValueError(why.value.decode())
        programs.append((c.c_void_p(handle), prefix))
    metadata, output = hashlib.sha256(), hashlib.sha256()
    errors = []
    for name in names:
        m, d = read(Path("vectors") / (name + ".txt"))
        cols = int(m["n_in"])
        for i in (0, 1):
            die = f"d{i}."
            start, rows, warps = (int(m[die + key]) for key in ("first_row", "rows", "warps"))
            stop = start + rows
            signs = words(d["output_signs"][start // 32:stop // 32])
            keep = d["mask"][start:stop]
            mask = (c.c_uint8 * rows)(*keep) if keep else None
            packed = (c.c_uint8 * (480 * (rows // 128)))()
            streams, inputs, x = words(d[die + "upload"]), words(d["input_signs"]), words(d["x"])

            def paired(values):
                scales = words(values)
                if lib.pack(scales, signs, mask, packed, rows // 128) != rows // 128:
                    raise ValueError(f"unrepresentable S30 metadata in {name} die {i}")
                old = run(lib, programs[0], name, cols, rows, warps, [streams, scales, inputs, signs, mask, x])
                new = run(lib, programs[1], name, cols, rows, warps, [streams, packed, inputs, None, None, x])
                if old != new:
                    raise ValueError(f"PTX output or scratch differs for {name} die {i}")
                if any(not on and bits for on, (bits,) in zip(keep, struct.iter_unpack("<I", new[0]))):
                    raise ValueError(f"PTX masked row must be positive zero for {name} die {i}")
                got = struct.unpack(f"<{rows}f", new[0])
                if not all(map(math.isfinite, got)):
                    raise ValueError(f"nonfinite PTX result for {name} die {i}")
                return got

            got = paired(d["scales"][start:stop])
            metadata.update(packed)
            expected = struct.unpack(f"<{rows}f", bytes(words(d[die + "y"])))
            err = math.sqrt(math.fsum((a - b)**2 for a, b in zip(got, expected)) / math.fsum(b*b for b in expected))
            if not err <= 1e-4:
                raise ValueError(f"PTX result differs from reference for {name} die {i}, relative L2 {err}")
            errors.append(err)
            output.update(words(d[die + "y"]))
            # The reviewed scales all end in 0x00. Exercise the rest of the range
            # separately so these rows never enter the reviewed fixture digests.
            if paired(varied_scales(rows)) == got:
                raise ValueError(f"PTX output did not respond to scale changes for {name} die {i}")
    print(f"PTX: {len(errors)} halves, identical v4c and S30 outputs and scratch, worst relative L2 {max(errors):.9g}")
    print(f"PTX: {len(errors)} varied-scale halves also match bit for bit")
    return metadata.hexdigest(), output.hexdigest()
