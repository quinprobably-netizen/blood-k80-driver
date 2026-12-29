"""The line protocol of `fitq-run serve` and `fitq-decode serve` (engine/decode/main.blood).

One operation a line, one answer a line. Five operations feed tokens. Three more are for a prompt that was changed near its end:
  MARK ID POSITION                keeps what it takes to come back to this point later. Feeds nothing
  EDIT ID POSITION TOKEN...       goes back there and feeds other tokens, all in one. Answers like MORE
  EDITPUSH ID POSITION TOKEN...   the same, and answers like PUSH
A worker has one mark, the last, and can go back there any number of times. PROMPT and FIRST make it useless. Each ID is higher than all
before it, for as long as the worker lives.
GENERATE isn't used here, because stop strings, a client that left and the lease are looked at after each token.
"""
import math
import re
import struct
from collections import deque

COMMANDS = ("PROMPT", "FIRST", "PUSH", "MORE", "STEP", "MARK", "EDIT", "EDITPUSH")
STARTS = ("PROMPT", "FIRST")  # forget the conversation first, and its mark with it
MARKED = ("MARK", "EDIT", "EDITPUSH")  # name a mark and its position before any token
SCORED = ("PROMPT", "MORE", "STEP", "EDIT")  # answer with the best tokens
ANSWERS = ("TOP", "OK")  # with scores and without
CANDIDATES = 20
MOST_LINE = 65536
NUMBER = re.compile(r"-?[0-9]+(\.[0-9]+)?([eE][-+]?[0-9]+)?")


class Broken(Exception):
    """A line that the protocol doesn't have."""


def insist(right, what):
    if not right:
        raise Broken(what)


def whole(text, limit):
    insist(re.fullmatch(r"[0-9]{1,10}", text) and int(text) < limit, f"{text[:40]!r} is not a number below {limit}")
    return int(text)


def positive(text):
    """The number of a mark or a position. Neither is a token, so the vocabulary is no limit for it."""
    n = whole(text, 1 << 32)
    insist(n > 0, "a mark and its position are numbers from 1")
    return n


def number(text):
    insist(NUMBER.fullmatch(text) and math.isfinite(float(text)), f"{text[:40]!r} is not a finite number")
    return float(text)


def single(text):
    """The FP32 number that the engine printed. Its choice of a token is made from these, so ours has to be."""
    try:
        return struct.unpack("<f", struct.pack("<f", number(text)))[0]
    except OverflowError:
        raise Broken(f"{text[:40]!r} is not an FP32 number") from None


def request(line, chunk, vocabulary):
    """(command, tokens), and for one of MARKED (command, tokens, number of the mark, its position)"""
    command, *words = line.split(" ")
    insist(command in COMMANDS, f"unknown operation {command[:40]!r}")
    mark = []
    if command in MARKED:
        insist(len(words) >= 2, f"{command} without a mark and its position")
        mark, words = [positive(w) for w in words[:2]], words[2:]
    if command == "MARK":
        insist(not words, "MARK takes no tokens")
    else:
        insist(1 <= len(words) <= chunk, f"{len(words)} tokens in one operation, and 1 to {chunk} are allowed")
    insist(command != "STEP" or len(words) == 1, "STEP takes one token")
    return command, [whole(w, vocabulary) for w in words], *mark


def reply(line, command, position, vocabulary):
    """[(token, score)], the best first, or None for an operation without scores. `position` is where the worker has to be."""
    words = line.split(" ")
    scored = command in SCORED
    insist(words[0] == ("TOP" if scored else "OK"), f"{command} was answered with {line[:160]!r}")
    insist(len(words) == (5 + 2 * CANDIDATES if scored else 3), f"{words[0]} with {len(words)} fields")
    insist(whole(words[1], 1 << 32) == position, f"the worker is at token {words[1]}, not {position}")
    insist(number(words[2]) >= 0, "a negative time")
    if not scored:
        return None
    insist(0 < number(words[3]) <= 1.000001, "a probability outside 0 to 1")
    whole(words[4], 1 << 32)
    top = [(whole(t, vocabulary), single(s)) for t, s in zip(words[5::2], words[6::2])]
    insist(len({t for t, _ in top}) == CANDIDATES, "a candidate twice")
    insist(all(a[1] >= b[1] for a, b in zip(top, top[1:])), "candidates out of order")
    return top


class Lines:
    """Bytes in, whole lines out. The end of the stream leaves an unfinished line in `rest`."""

    def __init__(self):
        self.ready, self.rest, self.ended = deque(), b"", False

    def feed(self, data):
        if not data:
            self.ended = True
            return
        *whole_lines, self.rest = (self.rest + data).split(b"\n")
        insist(len(self.rest) <= MOST_LINE and all(len(x) <= MOST_LINE for x in whole_lines), "a line that is too long")
        try:
            self.ready.extend(x.decode("ascii") for x in whole_lines)
        except UnicodeDecodeError:
            raise Broken("a line that is not ASCII") from None

    def quiet(self):
        return not self.ready and not self.rest
