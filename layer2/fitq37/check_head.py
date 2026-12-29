"""Exercise the last projection block of one die's lm_head without allocating a model."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path("projection/verify").resolve()))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import decode
import jobs
import machine
from verify_launch import insist, plan, program


ROWS, INPUTS = 131072, 3072
FIRST = ROWS - 128
PROJECTION = "fitq_project_fq6"


def main():
    # These byte counts are independent fixtures in k80/k80_tests.blood.
    sizes = [301989888, 524288, 384, 16384, 0, 12288, 524288, 12800]
    for name in ("fitq_input", PROJECTION):
        sizes.extend([len(program(name))+256, 512, 256])
    spans = [((i+4) << 33, size) if size else (0, 0) for i, size in enumerate(sizes)]
    stream_base = (8 << 32) - 256  # Cross a 4 GiB boundary after the first 256 bytes.
    spans[0] = (stream_base, sizes[0])
    pair = plan("fq6", ROWS, INPUTS, spans)
    plan("fq6", ROWS, INPUTS, [(stream_base, sizes[0]-1)] + spans[1:], True)
    listing = decode.listing("out/cuobjdump")
    small = jobs.Job("fq6", 128, INPUTS, "lm_head", mask=False)

    def read_stream(offset, count):
        tile, byte = divmod(offset, 192)
        col, row = divmod(tile, ROWS//16)
        insist(row >= FIRST//16 and byte + 4*count <= 192, ("outside last 128 rows", offset))
        start = (col*8 + row-FIRST//16)*48 + byte//4
        return small.streams[start:start+count]

    def run(name, step, memory):
        words = jobs.unpack(pair[792*step:792*step+768])
        blocks = words[12]
        insist(blocks == (24, 1024)[step], ("wrong grid", blocks))
        code = machine.Program([(at, op) for at, op, _, _ in listing[name]])
        for b in range(blocks-1 if step else 0, blocks):
            machine.Warp(code, memory, words[64:],
                         {"SR_CTAID.X": b, "SR_CTAID.Y": 0, "SR_TID.Y": 0}).run()

    first = machine.Memory()
    first.add("signs", spans[2][0], jobs.pack(small.input_signs))
    first.add("x", spans[5][0], jobs.pack(small.x))
    first.add("scratch", spans[7][0], jobs.pack([jobs.FILL]*(INPUTS+128)), True)
    run("fitq_input", 0, first)
    scratch = first.words("scratch")
    rotated = jobs.oracle("projection/emit", "fitq_input", small)
    written = INPUTS + INPUTS//128
    insist(scratch[:written] == rotated[:written] and set(scratch[written:]) == {jobs.FILL}, "input transform")

    second = machine.Memory()
    second.add_made("streams", *spans[0], read_stream)
    second.add("scales", spans[1][0]+4*FIRST, jobs.pack(small.row_scales))
    second.add("signs", spans[3][0]+FIRST//8, jobs.pack(small.output_signs))
    second.add("scratch", spans[7][0], jobs.pack(scratch))
    second.add("y", spans[6][0]+4*FIRST, jobs.pack([jobs.FILL]*128), True)
    run(PROJECTION, 1, second)
    expect = jobs.oracle("projection/emit", PROJECTION, small, rotated)
    insist(second.words("y") == expect and jobs.FILL not in expect, "last projection block")
    print("lm_head: 131072 x 3072 FQ6 per die, 301989888-byte sparse stream, one byte short refused")
    print("lm_head: all 24 input blocks and projection block 1023 of 1024 match Blood scalar results bitwise")


if __name__ == "__main__":
    main()
