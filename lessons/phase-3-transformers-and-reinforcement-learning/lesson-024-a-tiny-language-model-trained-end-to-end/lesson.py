"""
Lesson 024 - A tiny language model, trained end to end

Everything from lessons 021-023, put to work. We write a small corpus of depot
radio logs (generated here, with rules we know), turn it into characters,
measure what simple counting achieves, then train a stack of lesson 023's
blocks to predict the next character. We watch the loss fall, sample text from
it, and check the samples against the rules: is it spelling, is it grammar,
can it do the depot's arithmetic, and is it inventing lines or copying them?

Run it with (inside your venv):

    python lesson.py

Read it alongside README.md in this folder. Each numbered section here matches
a numbered section there. It saves one figure, `output/tiny_lm.png`, next to
this script (ignored by git). Training takes about a minute on a laptop CPU.
"""

import math
import re
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)
np.set_printoptions(precision=3, suppress=True)
rng = np.random.default_rng(24)
torch.manual_seed(24)
torch.set_num_threads(4)


def show(label, value):
    print(f"  {label:<52} -> {value}")


# ---------------------------------------------------------------------------
# 1. A corpus with rules we know
# ---------------------------------------------------------------------------
print("\n1. The corpus")
STATIONS = ["market", "hospital", "river", "college", "stadium", "harbour",
            "airport", "library", "bakery", "museum", "garden", "temple"]
HOURS = [f"{h}am" for h in range(6, 12)] + ["12pm"] + [f"{h}pm" for h in range(1, 10)]
CAP = 15                                    # every dock holds 15 bikes


def bikes(k):
    return f"{k} bike" if k == 1 else f"{k} bikes"


def log_line(rng):
    """One radio log. Two kinds of line, three rules:
    agreement ('1 bike', '2 bikes'), arithmetic (send CAP - n), and copying
    (the station named at the start is named again at the end)."""
    s, hr, k = rng.choice(STATIONS), rng.choice(HOURS), int(rng.integers(0, CAP + 1))
    if rng.random() < 0.7:
        tail = "it is full." if k == CAP else f"send {bikes(CAP - k)} to {s}."
        return f"at {hr} {s} had {bikes(k)}, {tail}"
    return f"{s} checked in at {hr} with {bikes(k)}."


lines = sorted({log_line(rng) for _ in range(9000)})
rng.shuffle(lines)
n_val = len(lines) // 10
val_lines, train_lines = lines[:n_val], lines[n_val:]
train_text, val_text = "\n".join(train_lines) + "\n", "\n".join(val_lines) + "\n"
chars = sorted(set(train_text + val_text))
stoi = {c: i for i, c in enumerate(chars)}
V = len(chars)
encode = lambda s: torch.tensor([stoi[c] for c in s])
decode = lambda ids: "".join(chars[i] for i in ids)
train_ids, val_ids = encode(train_text), encode(val_text)
show("distinct lines: train / validation (no overlap)", f"{len(train_lines)} / {len(val_lines)}")
show("characters: train / validation", f"{len(train_ids):,} / {len(val_ids):,}")
show("vocabulary (every distinct character)", f"{V}: {''.join(chars)!r}")
for l in train_lines[:3]:
    show("example", l)

# ---------------------------------------------------------------------------
# 2. What counting can do
# ---------------------------------------------------------------------------
print("\n2. Baselines, in nats per character (lower is better)")


def ngram_loss(order, alpha=0.1):
    """Count (previous order-1 chars -> next char) in train, add-alpha smoothing,
    score on validation. order=1 is the unigram, order=2 the bigram, ..."""
    from collections import Counter, defaultdict
    counts = defaultdict(Counter)
    t = train_text
    for i in range(order - 1, len(t)):
        counts[t[i - order + 1:i]][t[i]] += 1
    nll, v = 0.0, val_text
    for i in range(order - 1, len(v)):
        c = counts[v[i - order + 1:i]]
        nll -= math.log((c[v[i]] + alpha) / (sum(c.values()) + alpha * V))
    return nll / (len(v) - order + 1)


base = {"uniform": math.log(V)}
show("uniform guess: ln(V)", f"{base['uniform']:.3f}")
for order, name in [(1, "unigram"), (2, "bigram"), (4, "4-gram"), (8, "8-gram")]:
    base[name] = ngram_loss(order)
    show(f"{name} counts", f"{base[name]:.3f}")
# the floor: the generator makes 4 random choices per line (kind of line, station,
# hour, count); everything else is fixed by the rules. Spread over the characters:
p_kind = np.mean([l.startswith("at ") for l in lines])
h_line = -(p_kind * math.log(p_kind) + (1 - p_kind) * math.log(1 - p_kind)) \
    + math.log(len(STATIONS)) + math.log(len(HOURS)) + math.log(CAP + 1)
base["floor"] = h_line / (len(train_text) / len(train_lines))
show("floor: randomness per line / characters per line", f"{base['floor']:.3f} ({h_line:.2f} nats / {len(train_text) / len(train_lines):.1f})")

# ---------------------------------------------------------------------------
# 3. The model: lesson 023's block, stacked
# ---------------------------------------------------------------------------
print("\n3. The model")
CTX, D, H, LAYERS = 64, 64, 4, 3


class Block(nn.Module):
    """Lesson 023's pre-norm block."""

    def __init__(self, d, h):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, h, bias=False, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(approximate="tanh"), nn.Linear(4 * d, d))

    def forward(self, x, future):
        a = self.ln1(x)
        x = x + self.attn(a, a, a, attn_mask=future, need_weights=False)[0]
        return x + self.ffn(self.ln2(x))


class TinyLM(nn.Module):
    """Characters -> embeddings + learned positions -> blocks -> final norm ->
    one score per character in the vocabulary (the logits)."""

    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(V, D)
        self.pos = nn.Embedding(CTX, D)
        self.blocks = nn.ModuleList([Block(D, H) for _ in range(LAYERS)])
        self.ln = nn.LayerNorm(D)
        self.head = nn.Linear(D, V)

    def forward(self, idx):
        n = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(n))
        future = torch.triu(torch.ones(n, n, dtype=torch.bool), 1)
        for b in self.blocks:
            x = b(x, future)
        return self.head(self.ln(x))


def batch(ids, size):
    """Random windows of CTX characters; the target is the same window shifted by one."""
    start = torch.randint(0, len(ids) - CTX - 1, (size,))
    x = torch.stack([ids[s:s + CTX] for s in start])
    y = torch.stack([ids[s + 1:s + CTX + 1] for s in start])
    return x, y


@torch.no_grad()
def evaluate(model, ids, n_batches=20, size=64):
    g = torch.Generator().manual_seed(0)
    losses = []
    for _ in range(n_batches):
        start = torch.randint(0, len(ids) - CTX - 1, (size,), generator=g)
        x = torch.stack([ids[s:s + CTX] for s in start])
        y = torch.stack([ids[s + 1:s + CTX + 1] for s in start])
        losses.append(F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1)).item())
    return float(np.mean(losses))


model = TinyLM()
n_params = sum(p.numel() for p in model.parameters())
show("layers / width / heads / context", f"{LAYERS} / {D} / {H} / {CTX} characters")
show("parameters", f"{n_params:,}")
show("loss before training (ln V would be)", f"{evaluate(model, val_ids):.3f} ({math.log(V):.3f})")

# ---------------------------------------------------------------------------
# 4. Training
# ---------------------------------------------------------------------------
print("\n4. Training")
STEPS, BATCH, LR, WARMUP = 1500, 32, 3e-3, 100
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
lr_at = lambda s: LR * min(1, (s + 1) / WARMUP) * 0.5 * (1 + math.cos(math.pi * s / STEPS))
curve, checks = [], []
t0 = time.time()
for step in range(STEPS):
    for g in opt.param_groups:
        g["lr"] = lr_at(step)
    x, y = batch(train_ids, BATCH)
    loss = F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    curve.append(loss.item())
    if step % 250 == 0 or step == STEPS - 1:
        model.eval(); vl = evaluate(model, val_ids); model.train()
        checks.append((step, vl))
        show(f"step {step:>4}: train (last 50) / validation", f"{np.mean(curve[-50:]):.3f} / {vl:.3f}")
model.eval()
train_loss, val_loss = evaluate(model, train_ids), evaluate(model, val_ids)
show("final: train / validation", f"{train_loss:.3f} / {val_loss:.3f}")
show("training time", f"{time.time() - t0:.0f} s")
show("perplexity on validation: exp(loss)", f"{math.exp(val_loss):.2f} characters")

# ---------------------------------------------------------------------------
# 5. Sampling
# ---------------------------------------------------------------------------
print("\n5. Sampling")


@torch.no_grad()
def generate(prompt, n_chars, temperature, g):
    idx = encode(prompt)[None]
    for _ in range(n_chars):
        logits = model(idx[:, -CTX:])[0, -1] / temperature
        nxt = torch.multinomial(F.softmax(logits, -1), 1, generator=g)
        idx = torch.cat([idx, nxt[None]], 1)
    return decode(idx[0].tolist())


g = torch.Generator().manual_seed(5)
for temp in [1.0, 0.5]:
    print(f"  -- temperature {temp}, prompted with a newline --")
    for l in generate("\n", 180, temp, g).strip().split("\n")[:4]:
        print("    " + l)
print("  -- prompted with 'at 3pm museum had 9' --")
print("    " + generate("at 3pm museum had 9", 40, 0.5, g).split("\n")[0])
g = torch.Generator().manual_seed(6)
print("  -- an untrained model, same sampler --")
fresh = model
model = TinyLM().eval()
print("    " + generate("\n", 60, 1.0, g).strip().replace("\n", " | "))
model = fresh

# ---------------------------------------------------------------------------
# 6. Did it learn the rules?
# ---------------------------------------------------------------------------
print("\n6. Checking 400 sampled lines against the rules")
NUM = r"(\d+) (bikes?)"
SEND = re.compile(rf"^at ({'|'.join(HOURS)}) ([a-z]+) had {NUM}, (?:send {NUM} to ([a-z]+)|it is full)\.$")
CHECK = re.compile(rf"^([a-z]+) checked in at ({'|'.join(HOURS)}) with {NUM}\.$")
agree = lambda k, w: (int(k) == 1) == (w == "bike")


def judge(line):
    """Returns (well formed, agreement ok, arithmetic ok, copy ok); None = not applicable."""
    m = SEND.match(line)
    if m:
        hr, s, k, w, k2, w2, s2 = m.groups()
        known = s in STATIONS and int(k) <= CAP
        if k2 is None:
            return known, agree(k, w), int(k) == CAP, None
        return known and s2 in STATIONS, agree(k, w) and agree(k2, w2), int(k) + int(k2) == CAP, s == s2
    m = CHECK.match(line)
    if m:
        s, hr, k, w = m.groups()
        return s in STATIONS and int(k) <= CAP, agree(k, w), None, None
    return False, None, None, None


def score(lines_):
    res = [judge(l) for l in lines_]
    frac = lambda j: np.mean([r[j] for r in res if r[0] and r[j] is not None])
    return np.mean([r[0] for r in res]), frac(1), frac(2), frac(3)


g = torch.Generator().manual_seed(7)
results = {}
train_set = set(train_lines)
for temp in [1.0, 0.5]:
    samples = []
    while len(samples) < 400:
        samples += generate("\n", 600, temp, g).split("\n")[1:-1]
    samples = samples[:400]
    ok, ag, ar, cp = score(samples)
    novel = np.mean([s not in train_set for s in samples if judge(s)[0]])
    results[temp] = (ok, ag, ar, cp)
    show(f"T={temp}: well formed / agreement / arithmetic / copy",
         f"{ok:.1%} / {ag:.1%} / {ar:.1%} / {cp:.1%}")
    show(f"T={temp}: well-formed lines not in the training set", f"{novel:.1%}")
n_possible = 2 * len(STATIONS) * len(HOURS) * (CAP + 1)
show("a fresh line from the generator would be new", f"{1 - len(train_lines) / n_possible:.1%} ({n_possible:,} possible lines)")

# where is it still unsure? loss on each character of 300 validation lines,
# each read on its own so the model always sees the whole line so far
KINDS = {"first character of a line": lambda p: p.endswith("\n"),
         "first digit after 'had '": lambda p: p.endswith("had "),
         "first digit after 'send '": lambda p: p.endswith("send "),
         "first letter after ' to '": lambda p: p.endswith(" to ")}
per_kind = {k: [] for k in list(KINDS) + ["anything else"]}
with torch.no_grad():
    for l in val_lines[:300]:
        s = "\n" + l + "\n"
        ids = encode(s)
        nll = F.cross_entropy(model(ids[None, :-1])[0], ids[1:], reduction="none").numpy()
        for i, v in enumerate(nll):
            kind = next((k for k, f in KINDS.items() if f(s[:i + 1])), "anything else")
            per_kind[kind].append(v)
for k, v in per_kind.items():
    show(f"mean loss: {k}", f"{np.mean(v):.3f} nats ({len(v)} chars)")

# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
sm = np.convolve(curve, np.ones(25) / 25, mode="valid")
ax[0].plot(curve, alpha=0.3, color="C0")
ax[0].plot(np.arange(24, STEPS), sm, color="C0", label="train (smoothed)")
ax[0].plot(*zip(*checks), "o-", color="C1", label="validation")
for name, c in [("unigram", "C2"), ("bigram", "C3"), ("4-gram", "C4"), ("8-gram", "C5")]:
    ax[0].axhline(base[name], ls=":", color=c, label=name)
ax[0].axhline(base["floor"], ls="--", color="k", label="floor")
ax[0].set_xlabel("step"); ax[0].set_ylabel("cross-entropy (nats per char)")
ax[0].set_ylim(0, 3.6); ax[0].legend(fontsize=8)
ax[0].set_title("4. The loss falls past every counting baseline")
names = ["well formed", "agreement", "arithmetic", "copy"]
w = 0.35
for i, temp in enumerate([1.0, 0.5]):
    ax[1].bar(np.arange(4) + (i - 0.5) * w, results[temp], w, label=f"T = {temp}")
ax[1].set_xticks(range(4), names); ax[1].set_ylim(0, 1.05)
ax[1].set_title("6. Sampled lines that follow each rule"); ax[1].legend()
fig.tight_layout()
fig.savefig(OUT / "tiny_lm.png", dpi=110)
print(f"\nSaved {OUT.relative_to(HERE)}/tiny_lm.png")
