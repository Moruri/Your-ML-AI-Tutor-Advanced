"""
Lesson 033 - Tokenisers: bytes, subwords and what gets lost

A language model never sees letters. It sees a list of integers, and the
tokeniser decides what those integers mean. Today we build one by hand.

  1. Text is bytes: characters, UTF-8 and why a byte vocabulary can spell
     anything, including words it has never met.
  2. Byte-pair encoding (BPE) from scratch: learn merges from a small
     embedded corpus of rider messages, encode, decode, round-trip.
  3. Compression and the tokeniser tax: bytes per token as the vocabulary
     grows, for text like the training corpus and for a language it never
     saw.
  4. Quirks you can see: leading spaces, capitals, numbers and typos.
  5. What gets lost: a tiny model that counts letters from tokens, and how
     its accuracy falls as tokens get bigger.

Run it with (inside your venv):

    python lesson.py

Read it alongside README.md in this folder. Each numbered section here matches
a numbered section there. It saves `output/tokenisers.png` next to this script
(ignored by git). It needs only numpy and matplotlib, downloads nothing, and
takes a few seconds on a laptop CPU.
"""

import re
from collections import Counter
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
# The corpus: messages from a bike-share help desk, mostly English with some
# Swahili, as a Nairobi service would really see. Embedded, so nothing is
# downloaded. We grow it with a few templates so the merges have something to
# count, and keep the last lines aside as held-out text.
# ---------------------------------------------------------------------------
HAND = """\
The bike at the market station has a flat tyre. Please send someone.
My ride ended but the app still says the bike is in use.
Station 14 by the hospital is empty again this morning.
I was charged twice for the same ride on Monday.
The dock at the university gate will not release the bike.
Thank you, the new station near the stadium is great.
Can I pause a ride while I buy lunch?
The brakes on bike 2031 feel loose. I parked it at the bus terminal.
Why is the weekend pass more expensive this month?
The map shows five bikes at the library but there are none.
Baiskeli iko na pancha kwenye kituo cha soko.
Safari yangu imeisha lakini programu bado inasema baiskeli inatumika.
Kituo cha hospitali hakina baiskeli tena leo asubuhi.
Nimetozwa mara mbili kwa safari moja.
Asante, kituo kipya karibu na uwanja ni kizuri sana.
Breki za baiskeli hii ni mbovu, tafadhali angalieni.
The rider says the seat will not go down. Station 7, dock 3.
Refund requested for ride 88412, the bike stopped after two minutes.
Is there a student discount for the monthly pass?
The station by the river floods when it rains. Bikes are wet.
"""

PLACES = ["market", "hospital", "university", "stadium", "library", "river",
          "bus terminal", "railway", "museum", "city hall", "airport road"]
PLACES_SW = ["soko", "hospitali", "chuo kikuu", "uwanja", "maktaba", "mto",
             "stendi ya basi", "reli", "makumbusho"]
PROBLEMS = ["has a flat tyre", "will not unlock", "has loose brakes",
            "has a broken chain", "is missing a pedal", "has a bent wheel",
            "will not charge", "has a torn seat"]
PROBLEMS_SW = ["ina pancha", "haifunguki", "ina breki mbovu", "ina mnyororo uliokatika",
               "haina pedali", "ina gurudumu lililopinda"]


def grow(rng, n):
    lines = []
    for _ in range(n):
        p, b = rng.choice(PLACES), rng.integers(1000, 9999)
        k = rng.integers(0, 6)
        if k == 0:
            lines.append(f"Bike {b} at the {p} station {rng.choice(PROBLEMS)}.")
        elif k == 1:
            lines.append(f"The {p} station is empty. Please move {rng.integers(2, 12)} bikes there.")
        elif k == 2:
            lines.append(f"My ride from the {p} to the {rng.choice(PLACES)} cost {rng.integers(50, 400)} shillings.")
        elif k == 3:
            lines.append(f"Baiskeli {b} kwenye kituo cha {rng.choice(PLACES_SW)} {rng.choice(PROBLEMS_SW)}.")
        elif k == 4:
            lines.append(f"Kituo cha {rng.choice(PLACES_SW)} hakina baiskeli. Tafadhali leteni {rng.integers(2, 12)}.")
        else:
            lines.append(f"Thank you, the ride to the {p} was quick and the bike was clean.")
    return lines


rng = np.random.default_rng(33)
lines = HAND.strip().split("\n") + grow(rng, 900)
order = rng.permutation(len(lines))
lines = [lines[i] for i in order]
TRAIN_TEXT = "\n".join(lines[:-120])
HELD_TEXT = "\n".join(lines[-120:])

# A language the tokeniser never sees in training: the same kind of message in
# Spanish (Spain).
SPANISH = """\
La bicicleta de la estación del mercado tiene una rueda pinchada.
Mi viaje terminó pero la aplicación dice que la bicicleta sigue en uso.
La estación del hospital está vacía otra vez esta mañana.
Me han cobrado dos veces el mismo viaje el lunes.
Gracias, la nueva estación cerca del estadio es estupenda.
Los frenos de la bicicleta 2031 están flojos. La dejé en la terminal de autobuses.
"""

# ---------------------------------------------------------------------------
# 1. Text is bytes
# ---------------------------------------------------------------------------
print("1. Text is bytes")
for w in ["bike", "baiskeli", "café", "estación", "🚲", "Ñ"]:
    b = w.encode("utf-8")
    show(f"{w!r}: characters / bytes", f"{len(w)} / {len(b)}   {' '.join(f'{x:02x}' for x in b)}")
show("characters in the training corpus", f"{len(TRAIN_TEXT):,}")
show("distinct characters in it (all plain ASCII)", len(set(TRAIN_TEXT)))


# ---------------------------------------------------------------------------
# 2. Byte-pair encoding from scratch
#
# Pre-tokenise into words that carry their leading space (" station"), as
# GPT-2 style tokenisers do, so merges never cross a word boundary. Then
# start from bytes and repeatedly merge the most frequent adjacent pair.
# ---------------------------------------------------------------------------
PAT = re.compile(r" ?[^\W\d_]+| ?\d+| ?[^\s\w]+|\s+")


def pretokenise(text):
    return PAT.findall(text)


class BPE:
    def __init__(self, text, n_merges):
        words = Counter(tuple(w.encode("utf-8")) for w in pretokenise(text))
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.merges = {}  # (a, b) -> new id, in the order learned
        for k in range(n_merges):
            pairs = Counter()
            for w, f in words.items():
                for a, b in zip(w, w[1:]):
                    pairs[(a, b)] += f
            if not pairs:
                break
            (a, b), cnt = max(pairs.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))
            if cnt < 2:
                break
            new = 256 + k
            self.merges[(a, b)] = new
            self.vocab[new] = self.vocab[a] + self.vocab[b]
            words = Counter({self._apply(w, a, b, new): f for w, f in words.items()})
        self.rank = {p: i for i, p in enumerate(self.merges)}

    @staticmethod
    def _apply(w, a, b, new):
        out, i = [], 0
        while i < len(w):
            if i + 1 < len(w) and w[i] == a and w[i + 1] == b:
                out.append(new)
                i += 2
            else:
                out.append(w[i])
                i += 1
        return tuple(out)

    def encode_word(self, word):
        w = tuple(word.encode("utf-8"))
        while len(w) > 1:
            pair = min(zip(w, w[1:]), key=lambda p: self.rank.get(p, 1 << 30))
            if pair not in self.rank:
                break
            w = self._apply(w, *pair, self.merges[pair])
        return list(w)

    def encode(self, text):
        return [t for w in pretokenise(text) for t in self.encode_word(w)]

    def decode(self, ids):
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def pieces(self, ids):
        out = []
        for i in ids:
            try:
                out.append(self.vocab[i].decode("utf-8").replace(" ", "·"))
            except UnicodeDecodeError:  # part of a multi-byte character
                out.append("<" + self.vocab[i].hex() + ">")
        return out


print("\n2. Byte-pair encoding from scratch")
tok = BPE(TRAIN_TEXT, 400)
show("merges learned / vocabulary size", f"{len(tok.merges)} / {len(tok.vocab)}")
first = [tok.vocab[n].decode("utf-8", "replace").replace(" ", "·") for n in list(tok.merges.values())[:12]]
show("first 12 merges", " ".join(f"[{p}]" for p in first))
longest = sorted(tok.vocab.values(), key=len, reverse=True)[:6]
show("six longest tokens", " ".join(f"[{t.decode('utf-8', 'replace').replace(' ', '·')}]" for t in longest))
s = "The bike at the stadium station has loose brakes."
ids = tok.encode(s)
show("encode: " + s[:30] + "...", f"{len(s.encode())} bytes -> {len(ids)} tokens")
print("     " + " ".join(f"[{p}]" for p in tok.pieces(ids)))
print("     " + " ".join(str(i) for i in ids))
s2 = "Baiskeli kwenye kituo cha uwanja ina breki mbovu."
ids2 = tok.encode(s2)
show("encode (Swahili): " + s2[:22] + "...", f"{len(s2.encode())} bytes -> {len(ids2)} tokens")
print("     " + " ".join(f"[{p}]" for p in tok.pieces(ids2)))
probe = HELD_TEXT + SPANISH + "🚲 Ñandú 東京 zxqv"
show("round trip on held-out + Spanish + emoji + kanji", "exact" if tok.decode(tok.encode(probe)) == probe else "BROKEN")
s3 = "🚲 está en la estación"
show("an emoji and Spanish, never seen", " ".join(f"[{p}]" for p in tok.pieces(tok.encode(s3))))


# ---------------------------------------------------------------------------
# 3. Compression and the tokeniser tax
# ---------------------------------------------------------------------------
print("\n3. Compression: bytes per token as the vocabulary grows")
SW_HELD = "\n".join(l for l in HELD_TEXT.split("\n") if re.search(r"\b(kituo|baiskeli|safari)\b", l, re.I))
EN_HELD = "\n".join(l for l in HELD_TEXT.split("\n") if l not in SW_HELD.split("\n"))
MERGE_GRID = [0, 25, 50, 100, 200, 400, 800]
comp = {"English (held-out)": [], "Swahili (held-out)": [], "Spanish (never seen)": []}
toks = {}
for m in MERGE_GRID:
    t = tok if m == 400 else BPE(TRAIN_TEXT, m)
    toks[m] = t
    for name, txt in [("English (held-out)", EN_HELD), ("Swahili (held-out)", SW_HELD), ("Spanish (never seen)", SPANISH)]:
        comp[name].append(len(txt.encode()) / len(t.encode(txt)))
for name, vals in comp.items():
    show(f"{name}: bytes/token at " + "/".join(str(m) for m in MERGE_GRID[1::2]),
         "  ".join(f"{v:.2f}" for v in vals[1::2]))
en, es = comp["English (held-out)"][MERGE_GRID.index(400)], comp["Spanish (never seen)"][MERGE_GRID.index(400)]
show("tokens for the same bytes, Spanish vs English", f"{en / es:.2f}x as many")
show("merges actually learned when asked for 800", len(toks[800].merges))


# ---------------------------------------------------------------------------
# 4. Quirks you can see
# ---------------------------------------------------------------------------
print("\n4. Quirks you can see (400 merges)")
for w in ["station", " station", " Station", " STATION", " statoin"]:
    ids = tok.encode(w)
    show(f"{w!r}", f"{len(ids)} token(s) {ids}  " + " ".join(f"[{p}]" for p in tok.pieces(ids)))
for n in [" 7", " 14", " 2031", " 8841", " 88412", " 1000000"]:
    ids = tok.encode(n)
    show(f"number {n.strip()!r}", " ".join(f"[{p}]" for p in tok.pieces(ids)))
w = " brakes"
ids = tok.encode(w)
show("letters hidden inside ' brakes'", f"{len(ids)} token(s) " + " ".join(f"[{p}]" for p in tok.pieces(ids)))


# ---------------------------------------------------------------------------
# 5. What gets lost: count the letter 'r' from tokens
#
# Made-up words built from syllables, so nobody has memorised them. A model
# sees only a bag of token counts and has to predict how many 'r's the word
# holds (a linear model, fitted with ridge regression). With byte tokens the
# answer is one weight. With big tokens it must learn the spelling of every
# token, and words made of tokens it rarely saw go wrong.
# ---------------------------------------------------------------------------
print("\n5. What gets lost: counting letters from tokens")
SYL = ["ra", "ri", "ru", "re", "ro", "ar", "ka", "ki", "ma", "mo", "na", "ni", "ta", "tu",
       "la", "li", "sa", "si", "ba", "bu", "da", "ko", "wa", "ya", "nge", "mbo", "shi", "cha"]
rng5 = np.random.default_rng(5)


def word():
    k = rng5.integers(2, 6)
    return " " + "".join(rng5.choice(SYL, size=k))


w_bpe = [word() for _ in range(6000)]   # text the tokeniser learns from
w_tr = [word() for _ in range(500)]    # words the counter is trained on
w_te = [word() for _ in range(3000)]    # new words it is tested on
y_tr = np.array([w.count("r") for w in w_tr], float)
y_te = np.array([w.count("r") for w in w_te], float)
show("words for tokeniser / counter train / counter test", f"{len(w_bpe)} / {len(w_tr)} / {len(w_te)}")
COUNT_GRID = [0, 25, 100, 300, 1000]
count_res = []
for m in COUNT_GRID:
    t = BPE(" ".join(w_bpe), m)
    V = len(t.vocab)
    enc_tr = [t.encode_word(w) for w in w_tr]
    enc_te = [t.encode_word(w) for w in w_te]
    X_tr = np.zeros((len(w_tr), V))
    X_te = np.zeros((len(w_te), V))
    for i, e in enumerate(enc_tr):
        np.add.at(X_tr[i], e, 1)
    for i, e in enumerate(enc_te):
        np.add.at(X_te[i], e, 1)
    lam = 1e-2
    wts = np.linalg.solve(X_tr.T @ X_tr + lam * np.eye(V), X_tr.T @ y_tr)
    pred = X_te @ wts
    exact = np.mean(np.round(pred) == y_te)
    seen = X_tr.sum(axis=0)
    rare = np.mean([seen[i] < 3 for e in enc_te for i in e])
    unseen = np.array([any(seen[i] == 0 for i in e) for e in enc_te])
    ex_unseen = np.mean(np.round(pred[unseen]) == y_te[unseen]) if unseen.any() else np.nan
    tpw = np.mean([len(e) for e in enc_te])
    count_res.append((m, tpw, exact, rare))
    show(f"{len(t.merges):>4} merges: tokens/word | exact count | rare", f"{tpw:4.2f} | {exact:6.1%} | {rare:5.1%} of test tokens seen < 3 times")
    if unseen.any():
        print(f"{'':6}{unseen.mean():5.1%} of test words hold a token the counter never saw; exact on those: {ex_unseen:.1%}")
t_big = t
ex = " rarirumbo"
show("how the biggest tokeniser sees ' rarirumbo'", " ".join(f"[{p}]" for p in t_big.pieces(t_big.encode_word(ex))))


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
ax = axes[0]
for name, vals in comp.items():
    ax.plot(MERGE_GRID, vals, marker="o", label=name)
ax.set_xlabel("merges asked for")
ax.set_ylabel("bytes per token (higher = fewer tokens)")
ax.set_title("Compression, and the tokeniser tax")
ax.legend(fontsize=8)
ax = axes[1]
lens = [len(tok.vocab[i]) for i in tok.encode(EN_HELD)]
ax.hist(lens, bins=np.arange(0.5, max(lens) + 1.5), rwidth=0.85)
ax.set_xlabel("bytes in the token")
ax.set_ylabel("tokens in held-out English")
ax.set_title("What a token is, after 400 merges")
ax = axes[2]
ms = [max(r[0], 1) for r in count_res]
ax.semilogx(ms, [r[2] for r in count_res], marker="o", label="exact letter count (test words)")
ax.semilogx(ms, [r[3] for r in count_res], marker="s", label="test tokens seen < 3 times")
ax.set_xlabel("merges (0 plotted at 1)")
ax.set_ylim(-0.03, 1.03)
ax.set_title("Bigger tokens hide the letters")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "tokenisers.png", dpi=120)
print("\nSaved output/tokenisers.png")
