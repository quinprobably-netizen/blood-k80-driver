"""The decoder once more, in double precision and written the other way round, to compare `decode trace` with.

Nothing is shared with the Blood engine but the files that both read:
- A packed matrix is expanded to its plain numbers first, by the definition of FITQ 2.0. No input is ever rotated.
- A layer sees the whole text at once. The filter looks back into the text, attention into a list of rows. Only the
  delta rule has a state, kept as [value][key] and written as the outer product of its definition.
The formulas are those of the vLLM sources of the model (wide_residual.py, gdp.py, indexer.py, moe.py), without its fused
kernels, and the format is that of fitq_core.h.
"""
import json
import math
import random
import struct
from pathlib import Path

# words a tile: weights a step, bits a step, nibbles, fine bits, scale, delta, twice the centre, unit as FP32 bits
FORMATS = {
    12: (8, 12, 2, 0, 1, 0, 30, 0x3E19EED5), 14: (4, 7, 2, 0, 1, 0, 30, 0x3E24ED9B), 16: (4, 8, 3, 0, 1, 0, 45, 0x3E004030),
    20: (4, 10, 3, 0, 1, 0, 45, 0x3E05617A), 32: (4, 8, 3, 2, 1, 4, 57, 0x3DF62ACF), 36: (4, 10, 3, 2, 1, 4, 57, 0x3DFCE181),
    40: (4, 8, 3, 3, 4, 7, 229, 0x3D073D59), 44: (4, 6, 3, 4, 3, 4, 195, 0x3D1DDC2B), 48: (4, 8, 4, 4, 3, 4, 240, 0x3D116618),
}
FIRST = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
SECOND = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
MASK32 = 0xFFFFFFFF


def fine_bits(words, bits, step):
    """The extra bits of the four weights of a step, one a byte. `words` are those of the four rows of the step."""
    if bits == 0:
        return 0
    if bits == 2:
        return words[step // 4] >> 2 * (step % 4) & 0x03030303
    if bits == 4:
        return words[step // 2] >> 4 * (step % 2) & 0x0F0F0F0F
    u, j = words[step // 8 * 3:], step % 8
    if j == 6:
        return u[0] >> 6 & 0x03030303 | u[1] >> 4 & 0x04040404
    if j == 7:
        return u[1] >> 7 & 0x01010101 | u[2] >> 5 & 0x06060606
    return u[j // 2] >> 3 * (j % 2) & 0x07070707


def tile_levels(tile, form):
    """16 rows of 16 whole numbers."""
    each, bits, nibbles, fine, scale, delta, _, _ = form
    coarse = 256 // each * bits // 32
    ring = 0
    for w in tile[:coarse]:
        ring = ring << 32 | w
    size, window = 32 * coarse, 24 if bits == 6 else 32
    twice = ring << size | ring
    out = [[0] * 16 for _ in range(16)]
    for step in range(256 // each):
        state = twice >> size - bits * (step + 1) & (1 << window) - 1
        first, second = state * FIRST[step % 4] & MASK32, state * SECOND[step % 4] & MASK32
        group = 64 // each
        extra = fine_bits(tile[coarse + step // group * 2 * fine:], fine, step % group)
        for i in range(each):
            byte = 8 * (i % 4)
            if each == 8:
                product = second if i > 3 else first
                parts = [product >> byte & 15, product >> byte + 4 & 15]
            else:
                parts = [first >> byte & 15, first >> byte + 4 & 15, second >> byte & 15, second >> byte + 4 & 15][:nibbles]
            at = each * step + i
            out[at // 16][at % 16] = scale * sum(parts) + delta * (extra >> byte & 255)
    return out


def walsh(v):
    """128 numbers by the matrix of signs over the root of 128."""
    m = 1
    while m < 128:
        for i in range(0, 128, 2 * m):
            for j in range(i, i + m):
                v[j], v[j + m] = v[j] + v[j + m], v[j] - v[j + m]
        m *= 2
    return [x / math.sqrt(128) for x in v]


class Files:
    def __init__(self, root):
        words = (root / "index").read_text().split()
        assert words[0] == "nano1"
        count, sizes, at = int(words[1]), [int(n) for n in words[2:13]], 13
        self.files = [(root / f"model-{n:05d}-of-00010.safetensors").read_bytes() if size else b"" for n, size in enumerate(sizes)]
        assert [len(f) for f in self.files] == sizes
        self.entries, self.known = {}, {}
        for _ in range(count):
            name, kind = words[at:at + 2]
            n = 9 if kind == "P" else 3
            self.entries[name] = (kind, *words[at + 2:at + 2 + n])
            at += 2 + n
        assert at == len(words)

    def take(self, place, form):
        place = int(place)
        return struct.unpack_from("<" + form, self.files[place >> 40], place & (1 << 40) - 1)

    def __getitem__(self, name):
        """Rows of numbers, or numbers if there is one a row."""
        if name not in self.known:
            kind, rows, inputs, *rest = self.entries[name]
            rows, inputs = int(rows), int(inputs)
            if kind == "P":
                self.known[name] = self.expand(rows, inputs, *rest)
            else:
                n = rows * inputs
                if kind == "BF16":
                    raw = [struct.unpack("<f", struct.pack("<I", h << 16))[0] for h in self.take(rest[0], f"{n}H")]
                else:
                    raw = self.take(rest[0], f"{n}{'e' if kind == 'F16' else 'f'}")
                self.known[name] = list(raw) if inputs == 1 else [list(raw[r * inputs:(r + 1) * inputs]) for r in range(rows)]
        return self.known[name]

    def expand(self, rows, inputs, words, _, data, scales, input_signs, output_signs, mask):
        words = int(words)
        form = FORMATS[words]
        unit = struct.unpack("<f", struct.pack("<I", form[7]))[0]
        stream = self.take(data, f"{rows // 16 * (inputs // 16) * words}I")
        scale = self.take(scales, f"{rows}f")
        flip_in = self.take(input_signs, f"{inputs // 32}I")
        flip_out = self.take(output_signs, f"{rows // 32}I")
        keep = self.take(mask, f"{rows}B") if int(mask) else [1] * rows
        w = [[0.0] * inputs for _ in range(rows)]
        for c in range(inputs // 16):
            for r in range(rows // 16):
                at = (c * (rows // 16) + r) * words
                for i, line in enumerate(tile_levels(stream[at:at + words], form)):
                    row = 16 * r + i
                    w[row][16 * c:16 * c + 16] = [(v - form[6] / 2) * unit * scale[row] for v in line]
        # The transform of the inputs, moved to the matrix. It is its own transpose.
        for row in w:
            for b in range(0, inputs, 128):
                row[b:b + 128] = walsh(row[b:b + 128])
            for i in range(inputs):
                if flip_in[i // 32] >> i % 32 & 1:
                    row[i] = -row[i]
        for b in range(0, rows, 128):
            for i in range(inputs):
                for r, v in enumerate(walsh([w[b + r][i] for r in range(128)])):
                    w[b + r][i] = v
        return [[(-v if flip_out[r // 32] >> r % 32 & 1 else v) if keep[r] else 0.0 for v in w[r]] for r in range(rows)]


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def times(m, x):
    return [math.sumprod(row, x) for row in m]


def rms(x, weight, eps, group=None):
    group = group or len(x)
    out = []
    for g in range(0, len(x), group):
        part = x[g:g + group]
        size = math.sqrt(math.sumprod(part, part) / group + eps)
        out += [v / size * w for v, w in zip(part, weight[g:g + group])]
    return out


def layer_norm(x, scale, shift, eps):
    mean = math.fsum(x) / len(x)
    size = math.sqrt(math.fsum((v - mean) ** 2 for v in x) / len(x) + eps)
    return [(v - mean) / size * a + b for v, a, b in zip(x, scale, shift)]


def unit(x):
    size = math.sqrt(math.sumprod(x, x) + 1e-6)
    return [v / size for v in x]


class Decoder:
    def __init__(self, root):
        self.w = Files(root)
        self.c = json.loads((root / "config.json").read_text())["text_config"]
        # The smallest distance between something chosen and something left out. FP32 can choose otherwise below 1e-5.
        self.closest = math.inf
        # Exactly equal ones, such as positions that a clamp gives the score 0. There the lower place has to win everywhere.
        self.ties = 0

    def read(self, streams, logits, norm):
        gains = [sigmoid(v) for v in logits]
        return [rms([math.sumprod(gains, v) for v in zip(*s)], norm, self.c["rms_norm_eps"]) for s in streams]

    def write(self, streams, p, updates):
        keep = [1 - self.c["wide_residual_max_forget"] * sigmoid(-v) for v in self.w[f"{p}.writer.retention_logit"]]
        gain = [2 * sigmoid(v) for v in self.w[f"{p}.writer.write_logit"]]
        return [[[k * v + g * u for v, u in zip(lane, y)] for lane, k, g in zip(s, keep, gain)] for s, y in zip(streams, updates)]

    def best(self, score, n):
        order = sorted(range(len(score)), key=lambda i: (-score[i], i))
        if n < len(order) and score[order[n - 1]] > score[order[n]]:
            self.closest = min(self.closest, score[order[n - 1]] - score[order[n]])
        elif n < len(order):
            self.ties += 1
        return order[:n]

    def filtered(self, p, x, first):
        """Each channel over the whole text. `first` is the number of the first channel."""
        taps = self.w[f"{p}.conv1d.weight"]
        out = []
        for t in range(len(x)):
            row = []
            for i in range(len(x[0])):
                u = sum(taps[first + i][3 - back] * x[t - back][i] for back in range(4) if t >= back)
                row.append(u * sigmoid(u))
            out.append(row)
        return out

    def delta_product(self, p, xs):
        c, w = self.c, self.w
        heads, kn, vn, updates = c["gdp_n_qk_heads"], c["gdp_qk_head_dim"], c["gdp_v_head_dim"], c["gdp_num_householder"]
        raw = [[times(w[f"{p}.{name}_proj"], x) for x in xs] for name in "qkv"]
        q = self.filtered(p, raw[0], 0)
        k = self.filtered(p, raw[1], heads * kn)
        v = self.filtered(p, raw[2], heads * kn * (1 + updates))
        state = [[[0.0] * kn for _ in range(vn)] for _ in range(heads)]
        out = []
        for t, x in enumerate(xs):
            beta, decay = times(w[f"{p}.beta_proj.weight"], x), times(w[f"{p}.decay_proj.weight"], x)
            gate, y = times(w[f"{p}.o_gate_proj"], x), []
            for h in range(heads):
                rate = math.exp(w[f"{p}.A_log"][h]) * math.log(1 + math.exp(decay[h] + w[f"{p}.dt_bias"][h]))
                s = [[a * math.exp(-rate) for a in row] for row in state[h]]
                for n in range(h * updates, (h + 1) * updates):
                    key, value = unit(k[t][n * kn:(n + 1) * kn]), v[t][n * vn:(n + 1) * vn]
                    error = [a - b for a, b in zip(value, times(s, key))]
                    s = [[a + sigmoid(beta[n]) * e * b for a, b in zip(row, key)] for row, e in zip(s, error)]
                state[h] = s
                y += times(s, unit(q[t][h * kn:(h + 1) * kn]))
            y = [a / math.sqrt(kn) * g * sigmoid(g) for a, g in zip(y, gate)]
            out.append(times(w[f"{p}.o_proj"], rms(y, w[f"{p}.o_norm.weight"], c["rms_norm_eps"], vn)))
        zero = [[0.0] * len(raw[0][0]), [0.0] * len(raw[1][0]), [0.0] * len(raw[2][0])]
        last = [[r[t] if t >= 0 else z for r, z in zip(raw, zero)] for t in range(len(xs) - 3, len(xs))]
        kept = {
            "state": [state[h][j][i] for h in range(heads) for i in range(kn) for j in range(vn)],
            "filter": [last[back][part][i] for part in range(3) for i in range(len(zero[part])) for back in range(3)],
        }
        return out, kept

    def attention(self, p, xs):
        c, w = self.c, self.w
        heads, n, eps = c["num_attention_heads"], c["head_dim"], c["dsa_norm_eps"]
        ih, im = c["dsa_n_heads"], c["dsa_head_dim"]
        keys, values = [times(w[f"{p}.k_proj"], x) for x in xs], [times(w[f"{p}.v_proj"], x) for x in xs]
        index = [layer_norm(times(w[f"{p}.indexer_wk.weight"], x), w[f"{p}.indexer_k_norm.weight"], w[f"{p}.indexer_k_norm.bias"], eps) for x in xs]
        out = []
        for t, x in enumerate(xs):
            seen = range(t + 1)
            if t + 1 > c["dsa_topk"]:
                turned = layer_norm(x, w[f"{p}.indexer_q_input_norm.weight"], w[f"{p}.indexer_q_input_norm.bias"], eps)
                iq, weight = times(w[f"{p}.indexer_wq_b.weight"], turned), times(w[f"{p}.indexer_weights_proj.weight"], x)
                seen = self.best([sum(weight[i] * max(0.0, math.sumprod(iq[i * im:(i + 1) * im], index[j])) for i in range(ih)) for j in seen], c["dsa_topk"])
            q, y = times(w[f"{p}.q_proj"], x), []
            for h in range(heads):
                score = [math.sumprod(q[h * n:(h + 1) * n], keys[j]) / math.sqrt(n) for j in seen]
                share = [math.exp(s - max(score)) for s in score]
                y += [math.sumprod(share, [values[j][i] for j in seen]) / math.fsum(share) for i in range(n)]
            out.append(times(w[f"{p}.o_proj"], y))
        return out, {"keys": sum(keys, []), "values": sum(values, []), "index": sum(index, [])}

    def squared(self, x):
        clamp = self.c["squared_relu_tanh_clamp_scale"]
        return [(clamp * math.tanh(max(v, 0.0) / clamp)) ** 2 for v in x]

    def experts(self, p, xs):
        c, w = self.c, self.w
        out = []
        for x in xs:
            score = [sigmoid(v) for v in times(w[f"{p}.gate.weight"], x)]
            chosen = self.best([a + b for a, b in zip(score, w[f"{p}.router_biases"])], c["moe_num_experts_per_tok"])
            total = max(1 / 16384, sum(score[e] for e in chosen))
            down = times(w[f"{p}.routed_expert_down_proj"], x)
            each = [times(w[f"{p}.experts.{e}.w2"], self.squared(times(w[f"{p}.experts.{e}.w1"], down))) for e in chosen]
            mix = [math.sumprod([score[e] / total * c["moe_routed_scale"] for e in chosen], v) for v in zip(*each)]
            out.append(times(w[f"{p}.routed_expert_up_proj"], rms(mix, w[f"{p}.routed_expert_norm.weight"], c["rms_norm_eps"])))
        return out

    def run(self, tokens):
        """The scores after every token, and what each layer remembers after the last one."""
        c, w = self.c, self.w
        streams = [[w["embed_tokens.weight"][t]] * c["wide_residual_num_streams"] for t in tokens]
        memory, pattern, layer = [], c["hybrid_layer_pattern"], 0
        while pattern:
            mixer, after = pattern[0], pattern[1:2] if pattern[1:2] in ("-", "E") else ""
            pattern, p = pattern[1 + len(after):], f"layers.{layer}"
            xs = self.read(streams, w[f"{p}.attention_connection.reader.read_logit"], w[f"{p}.attention_norm.weight"])
            routed = self.experts(f"{p}.ffn", self.read(streams, w[f"{p}.ffn.shortcut_moe_reader.read_logit"], w[f"{p}.ffn.shortcut_moe_pre_norm.weight"])) if after == "E" else None
            ys, kept = (self.delta_product if mixer == "M" else self.attention)(f"{p}.mixer", xs)
            memory.append(kept)
            streams = self.write(streams, f"{p}.attention_connection", ys)
            if after:
                xs = self.read(streams, w[f"{p}.ffn_connection.reader.read_logit"], w[f"{p}.ffn_norm.weight"])
                first, second = ("shared_w1", "shared_w2") if routed else ("w1", "w2")
                ys = [times(w[f"{p}.ffn.{second}"], self.squared(times(w[f"{p}.ffn.{first}"], x))) for x in xs]
                if routed:
                    ys = [[a + b for a, b in zip(y, r)] for y, r in zip(ys, routed)]
                streams = self.write(streams, f"{p}.ffn_connection", ys)
            layer += 1
        last = self.read(streams, w["wide_residual_readout.read_logit"], w["norm.weight"])
        return [times(w["lm_head"], x) for x in last], memory


PARTS = ("state", "filter", "keys", "values", "index")


def flatten(scores, memory, ends):
    """In the order of `decode trace`: a name and numbers for each piece. `ends` are the places of the last token of each run."""
    out = [(f"scores after {n + 1}", scores[n]) for n in ends]
    return out + [(f"layer {l} {part}", kept[part]) for l, kept in enumerate(memory) for part in PARTS if part in kept]


def pieces(data, names):
    at, out = 0, []
    for name, numbers in names:
        out.append((name, struct.unpack_from(f"<{len(numbers)}f", data, at)))
        at += 4 * len(numbers)
    assert at == len(data), f"{len(data)} bytes, not {at}"
    return out


def distance(got, want):
    """Relative, by the length of the difference."""
    if not all(map(math.isfinite, got)):
        return math.inf
    return math.sqrt(math.fsum((a - b) ** 2 for a, b in zip(got, want, strict=True)) / math.fsum(b * b for b in want))


def fixture(root):
    return Decoder(Path(root))


class Random:
    """The numbers of numpy.random.RandomState(seed), which chat_session.py of the K80 engine draws from."""

    def __init__(self, seed):
        key = [seed]
        for i in range(1, 624):
            key.append((1812433253 * (key[-1] ^ key[-1] >> 30) + i) & MASK32)
        self.words = random.Random()
        self.words.setstate((3, (*key, 624), None))

    def draw(self):
        low, high = self.words.getrandbits(32), self.words.getrandbits(32)
        return min(math.nextafter(1.0, 0.0), ((high << 32) + low) / 2**64)


def choose(scores, numbers, temperature, top_p):
    """`sample_next` of chat_session.py."""
    best = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:20]
    if temperature == 0:
        return best[0]
    top = scores[best[0]]
    shares = [math.exp(scores[i] - top) for i in best]
    total, n = 0.0, 0
    while n < len(best):
        total += shares[n]
        n += 1
        if total >= top_p * sum(shares):
            break
    if n == 1:
        return best[0]
    warm = [math.exp((scores[i] - top) / temperature) for i in best[:n]]
    target = numbers.draw() * sum(warm)
    for i, share in zip(best, warm):
        target -= share
        if target < 0:
            return i
    return best[n - 1]
