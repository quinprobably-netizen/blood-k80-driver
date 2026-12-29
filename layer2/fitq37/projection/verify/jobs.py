"""Inputs for the kernels, and one launch of all their blocks on the CPU interpreter."""
import random
import struct
import subprocess

import decode
import machine

# Words of a tile, in the order of the format codes 0 to 8. Streams are in the order of version 4 everywhere here.
WORDS = {"fq1p5": 12, "fq1p75": 14, "fq2": 16, "fq2p5": 20, "fq4": 32, "fq4p5": 36, "fq5": 40, "fq5p5": 44, "fq6": 48}
KERNELS = ["fitq_input"] + [f"fitq_project_{c}" for c in WORDS]
GIB4 = 1 << 32


def pack(words):
    return struct.pack(f"<{len(words)}I", *words)


def unpack(data):
    return list(struct.unpack(f"<{len(data) // 4}I", data))


def program(code):
    """The instructions of a code section as this directory reads them."""
    text = []
    for n, w in enumerate(unpack64(code)):
        if n % 8:
            said = decode.decode(w, 8 * n)
            if said is None:
                raise SystemExit(f"no form for {w:#018x} at {8 * n:#x}")
            text.append((8 * n, said))
    return machine.Program(text)


def unpack64(code):
    return struct.unpack(f"<{len(code) // 8}Q", code)


class Job:
    """One projection. Everything is a list of words but the mask, which is bytes."""

    def __init__(self, code, rows, inputs, seed, mask=True, spread=0):
        r = random.Random(f"{code} {rows} {inputs} {seed}")

        def real(low, high):
            return machine.bits(r.uniform(low, high) * 2.0 ** r.randint(-spread, spread))
        self.code, self.rows, self.inputs = code, rows, inputs
        self.streams = [r.getrandbits(32) for _ in range(inputs // 16 * (rows // 16) * WORDS[code])]
        self.row_scales = [real(0.002, 0.02) for _ in range(rows)]
        self.output_signs = [r.getrandbits(32) for _ in range(rows // 32)]
        self.mask = bytes(r.choice([0, 1, 1, 1, 2, 128, 255]) for _ in range(rows)) if mask else None
        self.input_signs = [r.getrandbits(32) for _ in range(inputs // 32)]
        self.x = [real(-4, 4) for _ in range(inputs)]


def oracle(tool, name, job, scratch=None):
    """The answer of the compiler's own CPU reference."""
    if name == "fitq_input":
        data = pack([0, job.inputs, 0] + job.input_signs + job.x)
    else:
        data = pack([job.rows, job.inputs, int(job.mask is not None)] + job.streams + job.row_scales + job.output_signs)
        data += (job.mask or b"") + pack(scratch)
    return unpack(subprocess.run([tool, "oracle", name], input=data, capture_output=True, check=True).stdout)


FILL = 0x7FC0DEAD


def last_block(code, small, rows):
    """The 128 rows of `small` as the last ones of a matrix with `rows` rows, whose other rows hold something else."""
    size = 4 * WORDS[small.code]
    tiles = rows // 16
    m = machine.Memory()

    def streams(offset, count):
        tile, rest = divmod(offset, size)
        c, t = divmod(tile, tiles)
        if t < tiles - 8:
            raise machine.Fault("reads the streams of other rows")
        at = (8 * c + t - (tiles - 8)) * WORDS[small.code] + rest // 4
        return small.streams[at:at + count]
    total = small.inputs // 16 * tiles * size
    before = rows - 128
    p = {"streams": m.add_made("streams", GIB4 - 256, total, streams)}
    at = GIB4 + total + 0x1000 & ~15
    for key, data, writable in (
            ("row_scales", pack([FILL] * before + small.row_scales), False),
            ("output_signs", pack([0xFFFFFFFF] * (before // 32) + small.output_signs), False),
            ("mask", bytes([1]) * before + small.mask, False),
            ("scratch", pack(small.scratch), False), ("y", pack([FILL] * rows), True)):
        p[key] = m.add(key, at, data, writable)
        at += len(data) + 0x1000 & ~15
    params = []
    for key in ("streams", "row_scales", "input_signs", "output_signs", "mask", "x", "y", "scratch"):
        v = p.get(key, 0xDEAD_0000_0000)
        params += [v & 0xFFFFFFFF, v >> 32]
    machine.launch(program(code), m, params + [rows, small.inputs], (rows // 128 - 1, 0))
    y = m.words("y")
    return y[-128:] if set(y[:-128]) == {FILL} else None



def worn(scratch, inputs):
    """The same scratch with something left over from before where fitq_input writes nothing."""
    end = inputs + inputs // 128
    return scratch[:end] + [FILL] * (len(scratch) - end)


def run(code, name, job, scratch=None, shape=(32, 1), grid=None, token=0, bank2=(), rows=None, inputs=None, blind=False):
    """What the kernel leaves in its output buffer. Nothing that it did not write is anything but FILL.

    `blind` leaves out every buffer to read from, so that any load stops the run.
    """
    m = machine.Memory()
    at = [0]

    def buffer(label, data, writable=False):
        """Each has 4 GiB of its own, and the upper word of the address changes in its middle, or in the first sums."""
        at[0] += GIB4
        start = at[0] - (4 * job.inputs + 64 if label == "scratch" and job.mask is None else len(data) // 2 + 15 & ~15)
        if writable or not blind:
            m.add(label, start, data, writable)
        return start
    size = job.inputs + 128
    if name == "fitq_input":
        out = "scratch"
        p = {"input_signs": buffer("input_signs", pack(job.input_signs)), "x": buffer("x", pack(job.x)),
             "scratch": buffer("scratch", pack([FILL] * size), True)}
        blocks = job.inputs // 128
    else:
        out = "y"
        p = {"streams": buffer("streams", pack(job.streams)), "row_scales": buffer("row_scales", pack(job.row_scales)),
             "output_signs": buffer("output_signs", pack(job.output_signs)),
             "mask": buffer("mask", job.mask) if job.mask is not None else 0,
             "scratch": buffer("scratch", pack(scratch)), "y": buffer("y", pack([FILL] * job.rows), True)}
        blocks = job.rows // 128
    params = []
    for key in ("streams", "row_scales", "input_signs", "output_signs", "mask", "x", "y", "scratch"):
        # An argument that the kernel has no use for leads nowhere.
        v = p.get(key, 0xDEAD_0000_0000)
        params += [v & 0xFFFFFFFF, v >> 32]
    params += [job.rows if rows is None else rows, job.inputs if inputs is None else inputs]
    ready = code if isinstance(code, machine.Program) else program(code)
    for b in range(blocks if grid is None else grid):
        machine.launch(ready, m, params, (b, token), shape, bank2)
    return m.words(out)
