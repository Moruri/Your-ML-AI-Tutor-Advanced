"""
Lesson 034 - Sampling, temperature and the shape of a distribution

A language model doesn't write text. At every step it hands you a
probability for every token in its vocabulary, and a decoding rule picks
one. Today we look at the rules.

  1. One distribution, five ways to pick: softmax, temperature, greedy,
     top-k and nucleus (top-p), on a single next-word distribution.
  2. A small model to sample from: a word-level trigram model with
     smoothing, trained on embedded help-desk messages. Perplexity, and
     what it predicts.
  3. Same prompt, different rules: one sample from each.
  4. Measuring it: repetition, diversity, how often the output stays on
     familiar ground, and the trade-off curve between them.
  5. The tail and the thermostat: why rare tokens add up over a long
     answer, and fitting the temperature on held-out text.

Run it with (inside your venv):

    python lesson.py

Read it alongside README.md in this folder. Each numbered section here matches
a numbered section there. It saves `output/sampling.png` next to this script
(ignored by git). It needs only numpy and matplotlib, downloads nothing, and
takes a few seconds on a laptop CPU.
"""

import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)


def show(label, value):
    print(f"  {label:<52} -> {value}")


# ---------------------------------------------------------------------------
# Decoding rules. Each takes logits (log-probabilities up to a constant) and
# returns the probability vector we actually sample from.
# ---------------------------------------------------------------------------
def softmax(z, T=1.0):
    z = np.asarray(z, float) / T
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def greedy(z):
    p = np.zeros(len(z))
    p[int(np.argmax(z))] = 1.0
    return p


def top_k(z, k, T=1.0):
    p = softmax(z, T)
    keep = np.argsort(-p)[:k]
    q = np.zeros_like(p)
    q[keep] = p[keep]
    return q / q.sum()


def top_p(z, pmass, T=1.0):
    p = softmax(z, T)
    order = np.argsort(-p)
    cum = np.cumsum(p[order])
    n = int(np.searchsorted(cum, pmass) + 1)  # smallest set reaching pmass
    q = np.zeros_like(p)
    q[order[:n]] = p[order[:n]]
    return q / q.sum()


def entropy_bits(p):
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum()) + 0.0  # + 0.0 turns -0.0 into 0.0


# ---------------------------------------------------------------------------
# 1. One distribution, five ways to pick
# ---------------------------------------------------------------------------
print("1. One distribution, five ways to pick")
print("  a made-up next-word distribution for 'the bike at the ...'")
WORDS1 = ["station", "market", "hospital", "dock", "river", "library", "stadium",
          "airport", "museum", "moon", "banana", "seventeen"]
LOGITS1 = np.array([3.0, 2.1, 1.9, 1.5, 0.9, 0.8, 0.6, 0.2, 0.0, -1.5, -2.5, -3.0])
rules = {
    "T = 1 (the model as trained)": softmax(LOGITS1, 1.0),
    "T = 0.5 (sharper)": softmax(LOGITS1, 0.5),
    "T = 2 (flatter)": softmax(LOGITS1, 2.0),
    "greedy": greedy(LOGITS1),
    "top-k, k = 3": top_k(LOGITS1, 3),
    "top-p, p = 0.9": top_p(LOGITS1, 0.9),
}
print(f"  {'':<30}" + "".join(f"{w[:8]:>9}" for w in WORDS1[:6]) + f"{'moon':>9}{'banana':>9}  entropy  kept")
for name, p in rules.items():
    print(f"  {name:<30}" + "".join(f"{x:9.3f}" for x in p[:6]) + f"{p[9]:9.4f}{p[10]:9.4f}"
          f"  {entropy_bits(p):5.2f} b  {int((p > 0).sum()):>3}")
p1 = softmax(LOGITS1)
show("T = 1: chance of 'moon', 'banana' or 'seventeen'", f"{p1[9:].sum():.2%}")


# ---------------------------------------------------------------------------
# 2. A small model to sample from
#
# Word-level trigram model with interpolated smoothing: a mix of trigram,
# bigram and unigram estimates, so every word has some probability after any
# context. Not a Transformer, but it hands back a full distribution over the
# vocabulary at every step, which is all decoding needs.
# ---------------------------------------------------------------------------
HAND = """\
the bike at the market station has a flat tyre .
my ride ended but the app still says the bike is in use .
the station by the hospital is empty again this morning .
i was charged twice for the same ride on monday .
the dock at the university gate will not release the bike .
thank you , the new station near the stadium is great .
can i pause a ride while i buy lunch ?
the brakes on this bike feel loose , so i left it at the bus terminal .
why is the weekend pass more expensive this month ?
the map shows five bikes at the library but there are none .
the rider says the seat will not go down .
please refund my ride , the bike stopped after two minutes .
is there a student discount for the monthly pass ?
the station by the river floods when it rains .
"""
PLACES = ["market", "hospital", "university", "stadium", "library", "river",
          "bus terminal", "railway", "museum", "airport", "city hall"]
FAULTS = ["has a flat tyre", "will not unlock", "has loose brakes", "has a broken chain",
          "is missing a pedal", "has a bent wheel", "will not charge", "has a torn seat",
          "makes a loud noise", "has no lights"]
FEEL = ["great", "quick", "clean", "slow", "fine", "too expensive", "very helpful"]
WHEN = ["this morning", "last night", "on monday", "after work", "every day", "again today"]


def grow(rng, n):
    out = []
    for _ in range(n):
        a, b = rng.choice(PLACES, size=2, replace=False)
        k = rng.integers(0, 7)
        if k == 0:
            out.append(f"the bike at the {a} station {rng.choice(FAULTS)} .")
        elif k == 1:
            out.append(f"the {a} station is empty {rng.choice(WHEN)} , please send more bikes .")
        elif k == 2:
            out.append(f"my ride from the {a} to the {b} was {rng.choice(FEEL)} .")
        elif k == 3:
            out.append(f"i left the bike at the {a} because it {rng.choice(FAULTS)} .")
        elif k == 4:
            out.append(f"the app says the {a} station is full but the dock {rng.choice(FAULTS[1:2] + ['is empty', 'is broken'])} .")
        elif k == 5:
            out.append(f"thank you , the ride to the {a} was {rng.choice(FEEL)} {rng.choice(WHEN)} .")
        else:
            out.append(f"why was i charged twice for a ride from the {a} {rng.choice(WHEN)} ?")
    return out


rng = np.random.default_rng(34)
lines = HAND.strip().split("\n") + grow(rng, 1500)
lines = [lines[i] for i in rng.permutation(len(lines))]
train_lines, held_lines = lines[:-150], lines[-150:]
toks = lambda ls: " ".join(ls).split()
train_toks, held_toks = toks(train_lines), toks(held_lines)
VOCAB = sorted(set(train_toks))
IDX = {w: i for i, w in enumerate(VOCAB)}
V = len(VOCAB)


class Trigram:
    def __init__(self, words, lam=(0.7, 0.2, 0.1)):
        self.lam = lam
        ids = [IDX[w] for w in words]
        self.uni = np.bincount(ids, minlength=V) + 0.1
        self.uni = self.uni / self.uni.sum()
        self.bi = defaultdict(Counter)
        self.tri = defaultdict(Counter)
        for a, b in zip(ids, ids[1:]):
            self.bi[a][b] += 1
        for a, b, c in zip(ids, ids[1:], ids[2:]):
            self.tri[(a, b)][c] += 1
        self.cache = {}

    @staticmethod
    def _dist(counter):
        p = np.zeros(V)
        tot = sum(counter.values())
        if tot:
            for k, v in counter.items():
                p[k] = v / tot
        return p, tot > 0

    def probs(self, a, b):
        key = (a, b)
        if key not in self.cache:
            p3, h3 = self._dist(self.tri.get(key, {}))
            p2, h2 = self._dist(self.bi.get(b, {}))
            l3, l2, l1 = self.lam
            if not h3:
                l3, l2 = 0.0, l2 + l3
            if not h2:
                l2, l1 = 0.0, l1 + l2
            self.cache[key] = l3 * p3 + l2 * p2 + l1 * self.uni
        return self.cache[key]

    def logits(self, a, b):
        return np.log(self.probs(a, b))


model = Trigram(train_toks)


def nll_per_word(words, T=1.0):
    ids = [IDX.get(w) for w in words]
    tot, n = 0.0, 0
    for a, b, c in zip(ids, ids[1:], ids[2:]):
        if None in (a, b, c):
            continue
        p = softmax(model.logits(a, b), T)
        tot -= np.log(p[c])
        n += 1
    return tot / n


print("\n2. A small model to sample from")
show("training / held-out words, vocabulary", f"{len(train_toks):,} / {len(held_toks):,}, {V} words")
show("perplexity: uniform over the vocabulary", f"{V}")
show("perplexity: trigram model on held-out text", f"{np.exp(nll_per_word(held_toks)):.2f}")
ctx = ("at", "the")
p = model.probs(IDX[ctx[0]], IDX[ctx[1]])
top = np.argsort(-p)[:6]
show('top next words after "at the"', "  ".join(f"{VOCAB[i]} {p[i]:.2f}" for i in top))
show('entropy after "at the" / after "the bike"',
     f"{entropy_bits(p):.2f} bits / {entropy_bits(model.probs(IDX['the'], IDX['bike'])):.2f} bits")
for c in [("at", "the"), ("the", "bike"), ("charged", "twice")]:
    z = model.logits(IDX[c[0]], IDX[c[1]])
    show(f'words kept after "{c[0]} {c[1]}": top-k 5 / top-p 0.9', f"{int((top_k(z, 5) > 0).sum())} / {int((top_p(z, 0.9) > 0).sum())}")


# ---------------------------------------------------------------------------
# 3. Same prompt, different rules
# ---------------------------------------------------------------------------
def generate(rule, prompt=("the", "bike"), n=30, seed=0):
    g = np.random.default_rng(seed)
    ids = [IDX[w] for w in prompt]
    for _ in range(n):
        q = rule(model.logits(ids[-2], ids[-1]))
        ids.append(int(g.choice(V, p=q)))
    return [VOCAB[i] for i in ids]


DECODERS = {
    "greedy": greedy,
    "T = 0.5": lambda z: softmax(z, 0.5),
    "T = 1.0": lambda z: softmax(z, 1.0),
    "T = 1.5": lambda z: softmax(z, 1.5),
    "T = 3.0": lambda z: softmax(z, 3.0),
    "top-k, k = 5": lambda z: top_k(z, 5),
    "top-p, p = 0.9": lambda z: top_p(z, 0.9),
    "top-p 0.9 at T = 1.5": lambda z: top_p(z, 0.9, 1.5),
}
print('\n3. Same prompt, different rules (prompt "the bike", 30 words, seed 0)')
for name, rule in DECODERS.items():
    print(f"  {name:<22} {' '.join(generate(rule))}")


# ---------------------------------------------------------------------------
# 4. Measuring it
#
#   repetition: share of 3-grams inside one sample that already appeared
#               earlier in that sample (loops)
#   diversity:  distinct 2-grams across 100 samples / all 2-grams (variety
#               between answers)
#   familiar:   share of generated 3-grams that occur somewhere in the
#               training text (a rough proxy for "makes sense")
#   novel:      share of complete generated sentences that are not copied
#               word for word from the training text
# ---------------------------------------------------------------------------
TRAIN_TRI = set(zip(train_toks, train_toks[1:], train_toks[2:]))
TRAIN_SENT = set(train_lines)
PROMPTS = [("the", "bike"), ("my", "ride"), ("the", "station"), ("why", "was"), ("thank", "you")]


def measure(rule, n_samples=100, n=40):
    samples = [generate(rule, PROMPTS[s % len(PROMPTS)], n, seed=100 + s) for s in range(n_samples)]
    rep, fam, bigrams, sents = [], [], [], []
    for w in samples:
        tri = list(zip(w, w[1:], w[2:]))
        rep.append(1 - len(set(tri)) / len(tri))
        fam.append(np.mean([t in TRAIN_TRI for t in tri]))
        bigrams += list(zip(w, w[1:]))
        text = " ".join(w)
        sents += [s.strip() + " ." for s in text.split(" .")[1:-1] if s.strip()]
    nov = np.mean([s not in TRAIN_SENT for s in sents]) if sents else np.nan
    return np.mean(rep), len(set(bigrams)) / len(bigrams), np.mean(fam), nov


print("\n4. Measuring it (100 samples of 40 words, five prompts)")
print(f"  {'rule':<24}{'repetition':>12}{'diversity':>11}{'familiar':>10}{'novel':>8}")
table = {}
for name, rule in DECODERS.items():
    r = measure(rule)
    table[name] = r
    print(f"  {name:<24}{r[0]:12.1%}{r[1]:11.1%}{r[2]:10.1%}{r[3]:8.1%}")
TS = [0.3, 0.5, 0.7, 1.0, 1.3, 1.6, 2.0, 3.0]
KS = [1, 2, 3, 5, 10, 25]
PS = [0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99]
sweep = {
    "temperature": [measure(lambda z, T=T: softmax(z, T), 60) for T in TS],
    "top-k": [measure(lambda z, k=k: top_k(z, k), 60) for k in KS],
    "top-p": [measure(lambda z, q=q: top_p(z, q), 60) for q in PS],
}


# ---------------------------------------------------------------------------
# 5. The tail and the thermostat
# ---------------------------------------------------------------------------
print("\n5. The tail and the thermostat")
tail = []
for (a, b, c) in zip(held_toks, held_toks[1:], held_toks[2:]):
    if a not in IDX or b not in IDX:
        continue
    p = model.probs(IDX[a], IDX[b])
    q = top_p(np.log(p), 0.9)
    tail.append(p[q == 0].sum())
m = float(np.mean(tail))
show("mass outside the top-p 0.9 set, average per step", f"{m:.3f}")
for n in [1, 10, 40, 200]:
    show(f"chance of at least one tail word in {n} word(s), T = 1", f"{1 - (1 - m) ** n:.1%}")
g = np.random.default_rng(7)
hits = 0
for s in range(200):
    ids = [IDX["the"], IDX["bike"]]
    hit = False
    for _ in range(40):
        p = model.probs(ids[-2], ids[-1])
        c = int(g.choice(V, p=p))
        hit |= top_p(np.log(p), 0.9)[c] == 0
        ids.append(c)
    hits += hit
show("measured: T = 1 samples of 40 words with a tail word", f"{hits / 200:.1%}")

T_GRID = np.round(np.arange(0.5, 2.51, 0.1), 2)
nll_T = [nll_per_word(held_toks, T) for T in T_GRID]
best_T = T_GRID[int(np.argmin(nll_T))]
show("held-out perplexity at T = 0.5 / 1.0 / 2.0",
     " / ".join(f"{np.exp(nll_T[list(T_GRID).index(t)]):.2f}" for t in [0.5, 1.0, 2.0]))
show("temperature that best fits held-out text", f"{best_T:.1f} (perplexity {np.exp(min(nll_T)):.2f})")
# An overconfident model: trained on only 100 lines, with almost no smoothing.
over = Trigram(toks(train_lines[:100]), lam=(0.995, 0.004, 0.001))
model_keep, model = model, over
nll_over = [nll_per_word(held_toks, T) for T in T_GRID]
best_over = T_GRID[int(np.argmin(nll_over))]
model = model_keep
show("same, overconfident model (100 lines, ~no smoothing)",
     f"{best_over:.1f} (perplexity {np.exp(nll_over[list(T_GRID).index(1.0)]):.2f} -> {np.exp(min(nll_over)):.2f})")


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
ax = axes[0]
Tline = np.linspace(0.1, 4, 200)
ax.plot(Tline, [entropy_bits(softmax(LOGITS1, t)) for t in Tline], label="entropy (bits)")
ax.plot(Tline, [softmax(LOGITS1, t)[0] for t in Tline], label="P('station')")
ax.plot(Tline, [softmax(LOGITS1, t)[9:].sum() for t in Tline], label="P(moon, banana, seventeen)")
ax.axhline(np.log2(len(LOGITS1)), color="grey", ls=":", lw=1, label="uniform entropy")
ax.set_xlabel("temperature")
ax.set_title("One distribution, reshaped by temperature")
ax.legend(fontsize=8)
ax = axes[1]
for name, res in sweep.items():
    ax.plot([r[1] for r in res], [r[2] for r in res], marker="o", label=name)
ax.scatter([table["greedy"][1]], [table["greedy"][2]], color="k", zorder=5, label="greedy")
ax.set_xlabel("diversity (distinct 2-grams)")
ax.set_ylabel("familiar (3-grams seen in training)")
ax.set_title("The trade-off every decoder is choosing on")
ax.legend(fontsize=8)
ax = axes[2]
ax.plot(T_GRID, np.exp(nll_T), marker=".", label="smoothed model")
ax.plot(T_GRID, np.exp(nll_over), marker=".", label="overconfident model")
ax.set_xlabel("temperature")
ax.set_ylabel("held-out perplexity")
ax.set_title("Fitting the thermostat")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "sampling.png", dpi=120)
print("\nSaved output/sampling.png")
