"""y = mask * sign * H128(unit * scale * (W - centre) * H128(sign * x)) in whole numbers and fractions, without rounding.

Written from the definition of FITQ 2.0 alone, and the order of version 4 from the description in fitq_projection.h. The
ring of a tile is one number of 384 to 640 bits.
"""
from collections import namedtuple
from fractions import Fraction
import math

import machine

# Words of a tile, weights and bits of a step, bits of a state, nibbles and extra bits of a weight, what each counts,
# twice the centre, unit as FP32 bits.
Code = namedtuple("Code", "words weights step state nibbles fine scale delta centre2 unit")
CODES = {
    "fq1p5": Code(12, 8, 12, 32, 2, 0, 1, 0, 30, 0x3E19EED5), "fq1p75": Code(14, 4, 7, 32, 2, 0, 1, 0, 30, 0x3E24ED9B),
    "fq2": Code(16, 4, 8, 32, 3, 0, 1, 0, 45, 0x3E004030), "fq2p5": Code(20, 4, 10, 32, 3, 0, 1, 0, 45, 0x3E05617A),
    "fq4": Code(32, 4, 8, 32, 3, 2, 1, 4, 57, 0x3DF62ACF), "fq4p5": Code(36, 4, 10, 32, 3, 2, 1, 4, 57, 0x3DFCE181),
    "fq5": Code(40, 4, 8, 32, 3, 3, 4, 7, 229, 0x3D073D59), "fq5p5": Code(44, 4, 6, 24, 3, 4, 3, 4, 195, 0x3D1DDC2B),
    "fq6": Code(48, 4, 8, 32, 4, 4, 3, 4, 240, 0x3D116618),
}
FIRST = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
SECOND = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)


def order(code):
    """Where version 4 gets each half word of the eight tiles of a block, counted as they are stored, upper half first."""
    words = CODES[code].words
    ring = words - 8 * CODES[code].fine

    def quarter(l):
        """The half words of the ring that belong to rows 4l to 4l + 3."""
        first = l // 4 * 2 * words + l % 4 * (ring // 2)
        return list(range(first, first + ring // 2))

    def extra(l):
        """And their extra bits, by words."""
        first, count = l // 4 * words + ring + l % 4 * 2 * CODES[code].fine, 2 * CODES[code].fine
        return [[2 * n, 2 * n + 1] for n in range(first, first + count)]
    out = []
    if ring == 12:
        spare = [quarter(24 + n)[2 * j:2 * j + 2] for j in range(3) for n in range(8)]
        for l in range(24):
            out += quarter(l) + spare[l]
        for l in range(32):
            out += sum(extra(l), [])
    elif ring == 14:
        spare = [[quarter(2 * n)[6], quarter(2 * n + 1)[6]] for n in range(16)]
        spare += [quarter(28 + n)[2 * j:2 * j + 2] for j in (2, 1, 0) for n in range(4)]
        for l in range(28):
            out += quarter(l)[:6] + spare[l]
    else:
        for tile in range(0, 32, 4):
            mine = range(tile, tile + 4)
            for l in mine:
                out += quarter(l)[:8]
            for l in mine:
                out += sum(extra(l)[:8 if CODES[code].fine == 4 else 4], [])
            for l in mine:
                out += quarter(l)[8:] + (sum(extra(l)[4:], []) if CODES[code].fine == 3 else [])
    if sorted(out) != list(range(16 * words)):
        raise AssertionError(f"{code}: the order is none")
    return out


def reorder(code, stored):
    """What fitq_reorder() makes of it."""
    return _move(code, stored, order(code))


def stored(code, streams):
    """What was stored, from what is in the memory of the card."""
    back = order(code)
    inverse = [0] * len(back)
    for to, where in enumerate(back):
        inverse[where] = to
    return _move(code, streams, inverse)


def _move(code, words, where):
    size, out = 8 * CODES[code].words, []
    for first in range(0, len(words), size):
        halves = [h for w in words[first:first + size] for h in (w >> 16, w & 0xFFFF)]
        moved = [halves[n] for n in where]
        out += [high << 16 | low for high, low in zip(moved[::2], moved[1::2])]
    return out


def level(code, tile, row, column):
    """One weight of a tile as it is stored."""
    c = CODES[code]
    words = c.words - 8 * c.fine
    size, ring = 32 * words, 0
    for w in tile[:words]:
        ring = ring << 32 | w
    step = (16 * row + column) // c.weights
    # Turn the ring until the bits of this step are the last ones.
    turn = size - c.step * (step + 1)
    state = (ring >> turn | ring << size - turn) & (1 << c.state) - 1
    byte = column % 4
    pair = [state * k[step % 4] >> 8 * byte & 0xFF for k in (FIRST, SECOND)]
    if c.weights == 8:
        pair = pair[column % 8 // 4:]
    total = sum([v for b in pair for v in (b & 15, b >> 4)][:c.nibbles])
    if not c.fine:
        return total
    if c.fine == 3:
        # Eight steps in three words. The low six bits of each byte are two steps, and the top two of all three words
        # make the six bits of the last two steps.
        three = [w >> 8 * byte & 0xFF for w in tile[words + step // 8 * 3:][:3]]
        bits = sum((b & 63) << 6 * n for n, b in enumerate(three)) | sum((b >> 6) << 18 + 2 * n for n, b in enumerate(three))
        extra = bits >> 3 * (step % 8) & 7
    else:
        each = 8 // c.fine
        extra = tile[words + step // each] >> 8 * byte + c.fine * (step % each) & (1 << c.fine) - 1
    return c.scale * total + c.delta * extra


def transform(v):
    v = list(v)
    m = 1
    while m < len(v):
        for i in range(len(v)):
            if not i & m:
                v[i], v[i + m] = v[i] + v[i + m], v[i] - v[i + m]
        m *= 2
    return v


def real(bits):
    return Fraction(machine.f32(bits))


def negative(signs, i):
    return signs[i // 32] >> i % 32 & 1


def project(job):
    """The two norms of 1 / sqrt(128) make 1 / 128, so everything is a fraction."""
    c = CODES[job.code]
    streams = stored(job.code, job.streams)
    x = [real(v) * (-1 if negative(job.input_signs, i) else 1) for i, v in enumerate(job.x)]
    turned = [v for b in range(0, job.inputs, 128) for v in transform(x[b:b + 128])]
    centre = Fraction(c.centre2, 2) * sum(turned)
    out = []
    for b in range(0, job.rows, 128):
        v = []
        for row in range(b, b + 128):
            total = Fraction(0)
            for n in range(job.inputs // 16):
                at = (n * (job.rows // 16) + row // 16) * c.words
                tile = streams[at:at + c.words]
                total += sum(level(job.code, tile, row % 16, k) * turned[16 * n + k] for k in range(16))
            v.append((total - centre) * real(job.row_scales[row]) * real(c.unit) / 128)
        for i, y in enumerate(transform(v)):
            kept = job.mask is None or job.mask[b + i]
            out.append((-y if negative(job.output_signs, b + i) else y) if kept else Fraction(0))
    return out


def distance(got, want):
    """Relative L2 of FP32 bits against numbers."""
    y = [machine.f32(w) for w in got]
    if not all(map(math.isfinite, y)):
        return math.inf
    return math.sqrt(sum(float(a - b) ** 2 for a, b in zip(map(Fraction, y), want)) / sum(float(b) ** 2 for b in want))
