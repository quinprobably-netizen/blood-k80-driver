"""A tokenizer of 256 tokens for the fixture model, which has no more. Built like the real one: markers first, then ByteLevel.

It has a token for each byte it knows and joins nothing. All of ASCII is there, and enough of the rest for accents and emoji.
"""
import json
from pathlib import Path

MARKERS = """<unk> <s> </s> [INST] [/INST] [AVAILABLE_TOOLS] [/AVAILABLE_TOOLS] [TOOL_RESULTS] [/TOOL_RESULTS] [TOOL_CALLS] [IMG] <pad>
[IMG_BREAK] [IMG_END] [PREFIX] [MIDDLE] [SUFFIX] [SYSTEM_PROMPT] [/SYSTEM_PROMPT] [TOOL_CONTENT] <SPECIAL_20> <SPECIAL_21> <SPECIAL_22> <SPECIAL_23>
[AUDIO] [BEGIN_AUDIO] <SPECIAL_26> <SPECIAL_27> <SPECIAL_28> <SPECIAL_29> <SPECIAL_30> <SPECIAL_31> [ARGS] [CALL_ID] [THINK] [/THINK]
[MODEL_SETTINGS] [/MODEL_SETTINGS]""".split()
LEVEL = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}


def build(letters):
    """`letters` is chat.LETTERS."""
    order = [*range(9, 11), 13, *range(32, 127), *range(0x80, 0xC0), *range(0xC2, 0xF5)]
    order += [b for b in range(256) if b not in order]
    written = {b: c for c, b in letters.items()}
    vocabulary = {name: n for n, name in enumerate(MARKERS)}
    for b in order[:256 - len(MARKERS)]:
        vocabulary[written[b]] = len(vocabulary)
    return json.dumps({
        "version": "1.0", "truncation": None, "padding": None, "normalizer": None, "pre_tokenizer": LEVEL, "post_processor": None,
        "decoder": {**LEVEL, "add_prefix_space": True},
        "added_tokens": [{"id": n, "content": name, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}
                         for n, name in enumerate(MARKERS)],
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None, "end_of_word_suffix": None, "fuse_unk": False,
                  "byte_fallback": False, "ignore_merges": False, "vocab": vocabulary, "merges": []}})


def write(path, letters):
    Path(path).write_text(build(letters))
