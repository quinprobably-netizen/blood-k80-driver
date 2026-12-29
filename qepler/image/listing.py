"""Listings that NVIDIA's cuobjdump prints: name -> [(address, text, word, control byte or None)]."""
import re

LINE = re.compile(r"\s*/\*([0-9a-f]{4,5})\*/\s+(.*?)\s*;?\s*/\* 0x([0-9a-f]{16}) \*/\s*$")
CONTROL = re.compile(r"\s*/\* 0x([0-9a-f]{16}) \*/\s*$")


def tidy(text):
    return re.sub(r"\s+", " ", text.strip().rstrip(";").strip())


def read(lines):
    out, code, hints = {}, None, []
    for line in lines:
        m = re.search(r"Function : (\S+)", line)
        if m:
            code, hints = out.setdefault(m[1], []), []
            continue
        m = CONTROL.match(line)
        if m:
            hints = [int(m[1], 16) >> 2 + 8 * k & 0xFF for k in range(7)]
            continue
        m = LINE.match(line)
        if m:
            code.append((int(m[1], 16), tidy(m[2]), int(m[3], 16), hints.pop(0) if hints else None))
    return out
