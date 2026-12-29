"""Text to tokens and back: the checkpoint's chat template, the choice of a token, and text that is safe to send.

The template and its handling of quoted markers follow the reference chat-template helper, the choice follows engine/decode/sample.blood.
"""
import codecs
import hashlib
import itertools
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path


class Refused(ValueError):
    """The client's request can't be served. HTTP 400."""


def insist(right, what):
    if not right:
        raise Refused(what)


# ---- The tokenizer

def _byte_letters():
    """ByteLevel writes each byte as a printable letter. {letter: byte}"""
    plain = [*range(33, 127), *range(161, 173), *range(174, 256)]
    rest = [b for b in range(256) if b not in plain]
    return {**{chr(b): b for b in plain}, **{chr(256 + n): b for n, b in enumerate(rest)}}


LETTERS = _byte_letters()


class Tokenizer:
    """The model's tokenizer.json in Hugging Face's `tokenizers` 1.x, which the K80 kit uses already."""

    def __init__(self, path, sha256, vocabulary):
        import tokenizers
        data = Path(path).read_bytes()
        if hashlib.sha256(data).hexdigest() != sha256:
            raise ValueError(f"{path} doesn't have the configured SHA-256")
        whole = tokenizers.Tokenizer.from_str(data.decode())
        if not hasattr(whole, "compile"):
            raise ValueError(f"tokenizers {tokenizers.__version__} is too old, 1.0 is needed")
        self.table = whole.compile()
        if self.table.get_vocab_size() != vocabulary:
            raise ValueError(f"the tokenizer has {self.table.get_vocab_size()} tokens and the model {vocabulary}")
        self.controls = frozenset(i for i, t in self.table.added_tokens.items() if t.special)
        self.begin, self.end = self.control("<s>"), self.control("</s>")
        self.think, self.unthink = self.control("[THINK]"), self.control("[/THINK]")

    def control(self, name):
        i = self.table.token_to_id(name)
        if i is None or i not in self.controls:
            raise ValueError(f"the tokenizer has no marker {name}")
        return i

    def text(self, text):
        """A marker that somebody has typed is text here and never becomes one."""
        try:
            text.encode()
        except UnicodeEncodeError:
            raise Refused("a text has half a character in it, a surrogate without its partner") from None
        ids = self.table.encode(text, add_special_tokens=False, encode_special_tokens=True).ids
        insist(not self.controls.intersection(ids), "a marker of the chat template came out of ordinary text")
        return ids

    def piece(self, token):
        """The bytes of a token that is no marker."""
        return bytes(LETTERS[c] for c in self.table.id_to_token(token))


# ---- The template, without tools and pictures

class Marker(str):
    pass


def _plain(content, what):
    if isinstance(content, str):
        return content
    insist(isinstance(content, list) and all(isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str) for p in content),
           f"{what} is neither a text nor a list of texts")
    return "".join(p["text"] for p in content)


def parts(messages, effort):
    out = [Marker("<s>")]

    def block(tag, text):
        out.extend((Marker(f"[{tag}]"), text, Marker(f"[/{tag}]")))

    # All of them. In the checkpoint's template a plain string replaces the system texts before it, and only lists add up.
    system = "".join(_plain(m["content"], "the system message") for m in messages if m["role"] == "system")
    if system:
        block("SYSTEM_PROMPT", system)
    if effort is not None:
        block("MODEL_SETTINGS", json.dumps({"reasoning_effort": effort}))
    for m in messages:
        if m["role"] == "user":
            block("INST", _plain(m["content"], "a user message"))
        elif m["role"] == "assistant":
            if m.get("reasoning_content"):
                block("THINK", m["reasoning_content"])
            out.append(_plain(m["content"] if m.get("content") is not None else "", "an assistant message"))
            out.append(Marker("</s>"))
    return out


def encode(tokenizer, messages, effort):
    """Texts that touch are encoded together, as the template would render them."""
    ids, pending = [], []
    for part in [*parts(messages, effort), None]:
        if part is None or isinstance(part, Marker):
            if any(pending):
                ids.extend(tokenizer.text("".join(pending)))
            pending = []
            if part is not None:
                ids.append(tokenizer.control(part))
        else:
            pending.append(part)
    return ids


def last_instruction(tokenizer, prompt):
    """Where the last question begins, right behind its [INST]. Found among the tokens, because an [INST] that somebody has typed is text."""
    return len(prompt) - prompt[::-1].index(tokenizer.control("[INST]"))


# ---- The request

@dataclass(frozen=True)
class Request:
    prompt: tuple
    most: int
    temperature: float
    top_p: float
    seed: int
    stops: tuple
    stream: bool
    usage_chunk: bool


MESSAGE_KEYS = {"system": {"role", "content"}, "user": {"role", "content"}, "assistant": {"role", "content", "reasoning_content"}}
# They change nothing about the answer. Every other unknown key is refused, because it would be ignored.
HARMLESS = {"user", "metadata", "store", "service_tier", "prompt_cache_key", "safety_identifier"}
KNOWN = {"model", "messages", "temperature", "top_p", "seed", "stop", "stream", "stream_options", "max_tokens", "max_completion_tokens",
         "reasoning_effort"}
# The levels in the checkpoint's tekken.json. For null the template leaves the setting out, and "none" gets the same here.
EFFORTS = ("low", "high", "max")
NEUTRAL = {"n": (1,), "presence_penalty": (0,), "frequency_penalty": (0,), "logprobs": (False,), "tools": ([],), "tool_choice": ("none", "auto"),
           "response_format": ({"type": "text"},), "logit_bias": ({},)}


def _number(body, key, default, low, high, open_low=False):
    x = body.get(key)
    if x is None:
        return default
    insist(type(x) in (int, float) and (low < x if open_low else low <= x) and x <= high,
           f"{key} is a number {'above' if open_low else 'from'} {low} up to {high}")
    return float(x)


def _count(body, key):
    x = body.get(key)
    insist(x is None or type(x) is int and x >= 1, f"{key} is a whole number from 1")
    return x


def parse(tokenizer, body, name, context):
    insist(isinstance(body, dict), "the body is not a JSON object")
    for key, value in body.items():
        neutral = key in NEUTRAL and (value is None or value in NEUTRAL[key])
        insist(neutral or key in KNOWN or key in HARMLESS, f"{key} is not supported here" + (f", only {NEUTRAL[key][0]!r}" if key in NEUTRAL else ""))
    insist(body.get("model") in (None, name), f"there is only the model {name}")

    messages = body.get("messages")
    insist(isinstance(messages, list) and messages, "messages is a list with at least one message")
    for n, m in enumerate(messages):
        insist(isinstance(m, dict) and isinstance(m.get("role"), str) and m["role"] in MESSAGE_KEYS, f"message {n} has no role of system, user or assistant")
        extra = {k for k, v in m.items() if v is not None} - MESSAGE_KEYS[m["role"]]
        insist(not extra, f"message {n} has {', '.join(sorted(extra))}, which is not supported here")
        insist(m["role"] == "assistant" or m.get("content") is not None, f"message {n} has no content")
        reasoning = m.get("reasoning_content")
        insist(reasoning is None or isinstance(reasoning, str), f"message {n}: reasoning_content is not a text")
    insist(messages[-1]["role"] == "user", "the last message is not from the user")

    effort = body.get("reasoning_effort", "high")
    insist(effort in (None, "none", *EFFORTS), "reasoning_effort is none, low, high or max")
    seed = body.get("seed")
    insist(seed is None or type(seed) is int and 0 <= seed < 1 << 32, "seed is a whole number from 0 to 4294967295")
    stream = body.get("stream")
    insist(stream is None or isinstance(stream, bool), "stream is true or false")
    options = body.get("stream_options")
    if options is None:
        options = {}
    insist(isinstance(options, dict) and options.keys() <= {"include_usage"} and isinstance(options.get("include_usage", False), bool), "stream_options")
    stops = body.get("stop")
    if stops is None:
        stops = []
    stops = [stops] if isinstance(stops, str) else stops
    insist(isinstance(stops, list) and len(stops) <= 16 and all(isinstance(s, str) and 0 < len(s) <= 1000 for s in stops), "stop is up to 16 texts")

    prompt = encode(tokenizer, messages, None if effort == "none" else effort)
    insist(len(prompt) < context, f"the messages take {len(prompt)} tokens, and the context has {context}")
    room = context - len(prompt)
    most = _count(body, "max_completion_tokens") or _count(body, "max_tokens") or min(2048, room)
    insist(most <= room, f"the messages take {len(prompt)} tokens and the answer up to {most}, but the context has only {context}")
    return Request(prompt=tuple(prompt), most=most, temperature=_number(body, "temperature", 0.6, 0, 2), top_p=_number(body, "top_p", 0.95, 0, 1, True),
                   seed=random.getrandbits(32) if seed is None else seed, stops=tuple(stops), stream=bool(stream), usage_chunk=options.get("include_usage", False))


# ---- The choice of a token

def twister(seed):
    """MT19937 with the seeding of std::mt19937. random.seed() mixes the seed another way."""
    words = [seed]
    for n in range(1, 624):
        words.append(1812433253 * (words[-1] ^ words[-1] >> 30) + n & 0xFFFFFFFF)
    r = random.Random()
    r.setstate((3, (*words, 624), None))
    return r


class NoChoice(RuntimeError):
    """Every candidate is a marker that can't come here."""


class Sampler:
    """Top-p on the plain probabilities of the 20 best, then the temperature. Zero takes the best and draws nothing."""

    def __init__(self, seed, temperature, top_p):
        self.random, self.temperature, self.top_p = twister(seed), temperature, top_p

    def choose(self, top, banned=frozenset()):
        top = [c for c in top if c[0] not in banned]
        if not top:
            raise NoChoice("the model offers only markers that make no sense here")
        if self.temperature == 0:
            return top[0][0]
        best = top[0][1]
        # Added up one after the other, as the engine does. sum() rounds better, so it could keep more candidates and draw where the engine doesn't.
        reached = list(itertools.accumulate(math.exp(s - best) for _, s in top))
        kept = 1 + next(n for n, share in enumerate(reached) if share >= self.top_p * reached[-1])
        if kept == 1:
            return top[0][0]
        warm = [math.exp((s - best) / self.temperature) for _, s in top[:kept]]
        low, high = self.random.getrandbits(32), self.random.getrandbits(32)
        left = min(math.nextafter(1.0, 0.0), ((high << 32) + low) / 2**64) * list(itertools.accumulate(warm))[-1]
        for (token, _), share in zip(top, warm):
            left -= share
            if left < 0:
                return token
        return top[kept - 1][0]


# ---- Text that can be sent

class Text:
    """Whole characters only, and nothing that may turn out to be the beginning of a stop text."""

    def __init__(self, stops=()):
        self.decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self.stops, self.held, self.stopped = stops, "", False

    def push(self, data):
        return self._pass(self.decoder.decode(data))

    def _pass(self, more):
        self.held += more
        hits = [at for at in (self.held.find(s) for s in self.stops) if at >= 0]
        if hits:
            self.stopped = True
            out, self.held = self.held[:min(hits)], ""
            return out
        keep = max((n for s in self.stops for n in range(1, min(len(s), len(self.held) + 1)) if self.held.endswith(s[:n])), default=0)
        cut = len(self.held) - keep
        out, self.held = self.held[:cut], self.held[cut:]
        return out

    def flush(self):
        """At the end. A character that was cut off is dropped."""
        out, self.held = self.held, ""
        return out
