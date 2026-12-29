"""Validate the native QMD and bank as bytes, then run the emitted pair from those bytes."""
from pathlib import Path
import struct
import subprocess

import jobs
import machine


def insist(ok, detail):
    if not ok:
        raise ValueError(detail)


def program(name):
    return Path(f"out/{name}.bin").read_bytes()


def registers(name):
    # The ELF text section's high byte of sh_info is the register count.
    data = Path("out/projection.cubin").read_bytes()
    start, = struct.unpack_from("<Q", data, 40)
    count, = struct.unpack_from("<H", data, 60)
    for i in range(count):
        at = start + 64*i
        flags, _, offset, length = struct.unpack_from("<4Q", data, at+8)
        if flags == 6 and data[offset:offset+length] == program(name):
            return data[at+47]
    raise ValueError("text absent from ELF: " + name)


def plan(code, rows, inputs, spans, reject=False):
    request = struct.pack("<II", rows, inputs) + b"".join(struct.pack("<QQ", *s) for s in spans)
    result = subprocess.run(["projection/plan", code], input=request, capture_output=True, timeout=10)
    if reject:
        insist(result.returncode == 2 and not result.stdout, ("accepted bad launch", code, rows, inputs, spans))
        return
    insist(result.returncode == 0 and len(result.stdout) == 2*792, (result.returncode, result.stderr))
    return result.stdout


def check_bad(code, rows, inputs, spans):
    for r, n in ((0, inputs), (rows, 0), (rows + 1, inputs), (rows, inputs - 1), (2**32-1, 128), (128, 16512)):
        plan(code, r, n, spans, True)
    for i, (base, size) in enumerate(spans):
        if not base:
            continue
        other = spans[1 if i == 0 else 0][0]
        for wrong in ((base, size-1), (base+1, size), (1 << 40, size), (base, 2**64-1), (other, size)):
            candidate = spans.copy()
            candidate[i] = wrong
            plan(code, rows, inputs, candidate, True)
    plan("fq1", rows, inputs, spans, True)
    plan(code, rows, inputs, spans[:-1], True)
    plan(code, rows, inputs, spans + [(0, 0)], True)
    for absent in ((0, rows), (spans[4][0], 0)):
        plan(code, rows, inputs, spans[:4] + [absent] + spans[5:], True)
    print("planner: 81 invalid shapes, spans, masks, formats and lengths refused before output")


def run(programs, job, adverse=False):
    names = ("fitq_input", "fitq_project_" + job.code)
    rows, inputs = job.rows, job.inputs
    # Give the two kernels one scratch mapping. Each gets its own code, bank and QMD.
    payloads = [jobs.pack(job.streams), jobs.pack(job.row_scales), jobs.pack(job.input_signs),
                jobs.pack(job.output_signs), job.mask or b"", jobs.pack(job.x),
                jobs.pack([jobs.FILL]*rows), jobs.pack([jobs.FILL]*(inputs+128))]
    sizes = [len(x) for x in payloads]
    for name in names:
        sizes.extend([len(program(name))+256, 512, 256])
    spans = [((i+2) << 33, size) if size else (0, 0) for i, size in enumerate(sizes)]
    # Use nonzero low address words too. Streams and scratch straddle a 4 GiB boundary.
    for i in range(8):
        if spans[i][0]:
            spans[i] = (spans[i][0]-256, spans[i][1])
    if adverse:
        check_bad(job.code, rows, inputs, spans)
    blob = plan(job.code, rows, inputs, spans)
    for step, name in enumerate(names):
        off = step*792
        qmd = jobs.unpack(blob[off:off+256])
        bank = jobs.unpack(blob[off+256:off+768])
        commands = jobs.unpack(blob[off+768:off+792])
        b, d = (spans[9+3*step+i][0] for i in range(2))
        insist(commands == [0x200120ad, d >> 8, 0x200120af, 3, 0x20012044, 0], "launch words")
        insist(qmd[8] == 0 and qmd[12:14] == [(inputs if not step else rows)//128, 0x10001], "grid")
        insist(qmd[17:20] == [0, 32 << 16, 0x10001], "block")
        insist(qmd[20] & 255 == 1 and qmd[29:31] == [b & 0xffffffff, b >> 32 | 512 << 15], "bank")
        insist(qmd[45] == 0 and qmd[46] == registers(name) << 24, "resources")
        expected = bytearray(512)
        struct.pack_into("<II", expected, 0x28, 32, 1)
        struct.pack_into("<8QII", expected, 0x140, *(s[0] for s in spans[:8]), rows, inputs)
        insist(jobs.pack(bank) == expected, "arguments and launch builtins")
        memory = machine.Memory()
        for i in ((2, 5, 7) if not step else (0, 1, 3, 4, 6, 7)):
            if payloads[i]:
                memory.add(str(i), spans[i][0], payloads[i], i == 7-step)
        for block in range(qmd[12]):
            machine.Warp(programs[name], memory, bank,
                         {"SR_CTAID.X": block, "SR_CTAID.Y": 0, "SR_TID.Y": 0}).run()
        payloads[7-step] = jobs.pack(memory.words(str(7-step)))
    return jobs.unpack(payloads[6])
