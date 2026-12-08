"""
Lesson 036 - Context, windows and long documents

A model can only read so many tokens at once. Lesson 035 showed why that
limit is about memory; today we live inside it. Our document is a long
rider handbook with a dozen facts hidden at known places, and the question
every time is the same: which facts can the model still see?

  1. The document and the window: truncating from the end, the start or the
     middle, and which facts fall out.
  2. Chunking and stride: cutting the document into pieces, what gets split
     at the seams, and what overlap costs.
  3. Positions past the end of training: rotary positions, why angles the
     model never saw are a problem, and how position interpolation trades
     reach for resolution.
  4. Choosing what goes in: a fixed budget, the first chunks that fit versus
     the chunks that match the question, and the cost of reading everything.

Run it with (inside your venv):

    python lesson.py

Read it alongside README.md in this folder. Each numbered section here matches
a numbered section there. It saves `output/context.png` next to this script
(ignored by git). It needs only numpy and matplotlib, downloads nothing, and
takes a couple of seconds on a laptop CPU. Words stand in for tokens
throughout, as they did in lesson 034.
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
    print(f"  {label:<54} -> {value}")


# ---------------------------------------------------------------------------
# A long document with facts at known places.
# Filler sentences come from templates that reuse the same vocabulary as the
# facts (passes, stations, deposits, refunds), so finding a fact by keyword is
# not trivially easy.
# ---------------------------------------------------------------------------
rng = np.random.default_rng(36)
PLACES = ["market", "hospital", "university", "stadium", "library", "river", "museum",
          "airport", "railway", "bus terminal", "city hall", "harbour"]
THINGS = ["weekend pass", "monthly pass", "student pass", "day ticket", "e-bike", "cargo bike",
          "helmet", "child seat", "dock", "app", "refund", "deposit"]
FILLER = [
    "riders should check the {t} in the app before every trip .",
    "the {p} station is busy on weekday mornings , so plan a few extra minutes .",
    "staff at the {p} station can help with questions about the {t} .",
    "if the {t} is not working , report it from the app and choose another bike .",
    "the {t} terms may change , and we post every change on the website first .",
    "most riders who use the {t} start their trips near the {p} .",
    "please return bikes to a dock and wait for the green light before you leave .",
    "during heavy rain some docks near the {p} may close for safety .",
    "our help desk answers messages about the {t} seven days a week .",
    "a ride that ends outside a station may be charged an extra fee .",
]
FACTS = [  # (fact sentence, question, answer)
    ("the deposit for a weekend pass is 350 shillings and it is returned within five days .",
     "how much is the deposit for a weekend pass ?", "350"),
    ("riders under 16 must wear a helmet , and helmets can be borrowed at 9 stations .",
     "at how many stations can i borrow a helmet ?", "9"),
    ("an e-bike battery lasts about 42 kilometres on a full charge in normal weather .",
     "how far does an e-bike battery last on a full charge ?", "42"),
    ("the student pass costs 600 shillings a month with a valid university card .",
     "what does the student pass cost each month ?", "600"),
    ("lost property is kept at the city hall office for 30 days and then donated .",
     "how long is lost property kept ?", "30"),
    ("a cargo bike can carry up to 80 kilograms , including the rider's bags .",
     "how much weight can a cargo bike carry ?", "80"),
    ("refunds for double charges are paid back to the original card within 7 working days .",
     "how long does a refund for a double charge take ?", "7"),
    ("the night service runs until 23 hours on fridays and saturdays only .",
     "until what time does the night service run on fridays ?", "23"),
    ("a day ticket includes unlimited rides of up to 45 minutes each .",
     "how long can each ride on a day ticket be ?", "45"),
    ("child seats are fitted on 120 bikes , marked with a yellow sticker on the frame .",
     "how many bikes have a child seat ?", "120"),
    ("the harbour station has 64 docks , the largest in the network .",
     "how many docks does the harbour station have ?", "64"),
    ("to close your account , send a message to the help desk and allow 3 days .",
     "how long does it take to close my account ?", "3"),
]
N_SENT = 520
fact_slots = np.linspace(8, N_SENT - 8, len(FACTS)).astype(int)  # spread evenly, start to end
sentences, fact_of = [], {}
for i in range(N_SENT):
    if i in fact_slots:
        k = int(np.where(fact_slots == i)[0][0])
        fact_of[len(sentences)] = k
        sentences.append(FACTS[k][0])
    else:
        sentences.append(rng.choice(FILLER).format(t=rng.choice(THINGS), p=rng.choice(PLACES)))
words, sent_span = [], []
for s in sentences:
    w = s.split()
    sent_span.append((len(words), len(words) + len(w)))
    words += w
N = len(words)
fact_span = {k: sent_span[i] for i, k in fact_of.items()}  # fact id -> (start, end) in words


def visible(kept):
    """Facts whose whole sentence lies inside one of the kept (start, end) spans."""
    return {k for k, (a, b) in fact_span.items() if any(s <= a and b <= e for s, e in kept)}


# ---------------------------------------------------------------------------
# 1. The document and the window
# ---------------------------------------------------------------------------
print("1. The document and the window")
WIN = 1024
show("document length", f"{N:,} words, {len(sentences)} sentences, {len(FACTS)} facts")
show("window", f"{WIN:,} words ({WIN / N:.0%} of the document)")
show("fact positions (word offsets)", " ".join(str(fact_span[k][0]) for k in range(len(FACTS))))
strategies = {
    "keep the start (cut the end)": [(0, WIN)],
    "keep the end (cut the start)": [(N - WIN, N)],
    "keep start and end (cut the middle)": [(0, WIN // 2), (N - WIN // 2, N)],
}
for name, kept in strategies.items():
    v = visible(kept)
    print(f"    {name:<38} sees {len(v):>2}/{len(FACTS)} facts: {sorted(v)}")

# ---------------------------------------------------------------------------
# 2. Chunking and stride
# ---------------------------------------------------------------------------
print("\n2. Chunking and stride")


def fixed_chunks(size, stride):
    out, s = [], 0
    while True:
        out.append((s, min(s + size, N)))
        if s + size >= N:
            return out
        s += stride


def sentence_chunks(size):
    out, start, end = [], 0, 0
    for a, b in sent_span:
        if b - start > size and end > start:
            out.append((start, end))
            start = a
        end = b
    out.append((start, end))
    return out


print(f"    {'chunking':<34}{'chunks':>7}{'words read':>12}{'overhead':>10}{'facts split':>13}")
chunk_rows = []
for name, ch in [("fixed 128, no overlap", fixed_chunks(128, 128)),
                 ("fixed 128, stride 112 (overlap 16)", fixed_chunks(128, 112)),
                 ("fixed 128, stride 96 (overlap 32)", fixed_chunks(128, 96)),
                 ("fixed 128, stride 64 (overlap 64)", fixed_chunks(128, 64)),
                 ("sentences, up to 128", sentence_chunks(128))]:
    read = sum(e - s for s, e in ch)
    split = len(FACTS) - len(visible(ch))
    chunk_rows.append((name, len(ch), read, split))
    print(f"    {name:<34}{len(ch):>7}{read:>12,}{read / N - 1:>10.0%}{split:>13}")
fact_len = [b - a for a, b in fact_span.values()]
show("fact sentence length (words), min / max", f"{min(fact_len)} / {max(fact_len)}")

# Twelve facts is a small sample, so ask the same question of every sentence:
# with no overlap, what share of all 520 sentences is cut by a seam?
sizes = [32, 64, 128, 256, 512]
all_spans = sent_span
mean_len = np.mean([b - a for a, b in all_spans])
split_rate = []
for size in sizes:
    ch = fixed_chunks(size, size)
    cut = sum(not any(s <= a and b <= e for s, e in ch) for a, b in all_spans)
    split_rate.append(cut / len(all_spans))
show("sentences cut by a seam, chunk size " + "/".join(map(str, sizes)),
     " ".join(f"{r:.0%}" for r in split_rate))
show(f"rough expectation (mean length {mean_len:.1f} - 1) / chunk size",
     " ".join(f"{(mean_len - 1) / s:.0%}" for s in sizes))

# ---------------------------------------------------------------------------
# 3. Positions past the end of training
# ---------------------------------------------------------------------------
print("\n3. Positions past the end of training")
HD, BASE, L_TRAIN, L_NEW = 64, 10000.0, 1024, 4096
theta = BASE ** (-np.arange(0, HD, 2) / HD)  # one rotation speed per pair of dimensions


def rope(x, p, scale=1.0):
    """Rotate each pair (x[2i], x[2i+1]) by angle (p * scale) * theta_i."""
    a = (p * scale) * theta
    c, s = np.cos(a), np.sin(a)
    y = np.empty_like(x)
    y[0::2] = x[0::2] * c - x[1::2] * s
    y[1::2] = x[0::2] * s + x[1::2] * c
    return y


q, k = rng.normal(size=HD), rng.normal(size=HD)
s1 = rope(q, 10) @ rope(k, 3)
s2 = rope(q, 1010) @ rope(k, 1003)
show("score q at 10, k at 3  /  q at 1010, k at 1003", f"{s1:.6f} / {s2:.6f} (only the gap of 7 matters)")

# A pair of dimensions has "seen" an angle in training if some offset up to
# L_TRAIN produced it. Fast pairs wrap round the circle many times and have
# seen everything; slow pairs have only seen a small arc.
seen = np.minimum(L_TRAIN * theta, 2 * np.pi)
far = L_NEW * theta
unseen = (far > seen + 1e-9) & (seen < 2 * np.pi)
show(f"dimension pairs (of {HD // 2}) fully wrapped within {L_TRAIN} tokens", f"{int((L_TRAIN * theta >= 2 * np.pi).sum())}")
show(f"pairs pushed to angles never seen, at offset {L_NEW}", f"{int(unseen.sum())}")
show("slowest pair: arc seen in training / needed at 4096", f"{seen[-1]:.3f} / {far[-1]:.3f} rad")
scale = L_TRAIN / L_NEW
show(f"with position interpolation (scale {scale}): pairs unseen", f"{int(((L_NEW * scale * theta > seen + 1e-9) & (seen < 2 * np.pi)).sum())}")
show("fastest pair: angle between neighbours, before / after", f"{theta[0]:.2f} / {theta[0] * scale:.2f} rad")

# How well can attention tell neighbours apart? Average |score change| when the
# gap moves from d to d+1, over random q, k.
Q, K = rng.normal(size=(400, HD)), rng.normal(size=(400, HD))


def score(gap, sc):
    a = gap * sc * theta
    c, s = np.cos(a), np.sin(a)
    # rotating k by gap relative to q: sum over pairs of q.R(gap)k
    return ((Q[:, 0::2] * K[:, 0::2] + Q[:, 1::2] * K[:, 1::2]) * c
            + (Q[:, 1::2] * K[:, 0::2] - Q[:, 0::2] * K[:, 1::2]) * s).sum(1)


for sc, label in [(1.0, "original positions"), (scale, "interpolated positions")]:
    d = np.mean([np.abs(score(g + 1, sc) - score(g, sc)).mean() for g in range(1, 9)])
    show(f"score change, gap d -> d+1 (d = 1..8), {label}", f"{d:.2f}")

# ---------------------------------------------------------------------------
# 4. Choosing what goes in
# ---------------------------------------------------------------------------
print("\n4. Choosing what goes in")
BUDGET = 1024
chunks = sentence_chunks(128)
STOP = set("the a an and is to of for in on at it be can my i how what does do much many long "
           "with up until each are your , . ? '".split())


def bag(ws):
    return Counter(w for w in ws if w not in STOP)


df = Counter()
for s, e in chunks:
    df.update(set(bag(words[s:e])))


def score_chunk(question, s, e):
    """Word-overlap score with rarer words counting more (an idf weight)."""
    b, qb = bag(words[s:e]), bag(question.split())
    return sum(np.log(len(chunks) / df[w]) * min(b[w], 1) for w in qb if w in b)


def pick_first(budget):
    kept, used = [], 0
    for s, e in chunks:
        if used + (e - s) > budget:
            break
        kept.append((s, e))
        used += e - s
    return kept


def pick_matching(question, budget):
    order = sorted(chunks, key=lambda c: -score_chunk(question, *c))
    kept, used = [], 0
    for s, e in order:
        if used + (e - s) <= budget:
            kept.append((s, e))
            used += e - s
    return kept


hits = {"first chunks that fit": 0, "chunks that match the question": 0}
rank_of_answer = []
for k, (_, question, ans) in enumerate(FACTS):
    first = pick_first(BUDGET)
    match = pick_matching(question, BUDGET)
    hits["first chunks that fit"] += k in visible(first)
    hits["chunks that match the question"] += k in visible(match)
    order = sorted(chunks, key=lambda c: -score_chunk(question, *c))
    rank_of_answer.append(next(i for i, c in enumerate(order) if k in visible([c])) + 1)
show("chunks in the document / budget", f"{len(chunks)} chunks / {BUDGET} words")
for name, h in hits.items():
    show(f"questions whose fact is in the window: {name}", f"{h}/{len(FACTS)}")
show("rank of the right chunk, per question", " ".join(map(str, rank_of_answer)))
show("questions where it ranked first", f"{sum(r == 1 for r in rank_of_answer)}/{len(FACTS)}")
for k, r in enumerate(rank_of_answer):
    if k not in visible(pick_matching(FACTS[k][1], BUDGET)):
        print(f"    missed (rank {r}): {FACTS[k][1]}")
        print(f"        fact says: {FACTS[k][0]}")
read_all = sum(e - s for s, e in chunks)
show("read every chunk separately (map step): words read", f"{read_all:,} per question, {len(chunks)} model calls")
show("attention pairs: whole document at once / chunk by chunk",
     f"{N * N / 1e6:.1f} M / {sum((e - s) ** 2 for s, e in chunks) / 1e6:.2f} M")

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
ax = axes[0]
for row, (name, kept) in enumerate(strategies.items()):
    for s, e in kept:
        ax.barh(row, e - s, left=s, color="tab:blue", alpha=0.5)
ax.scatter([fact_span[k][0] for k in range(len(FACTS))], [-1] * len(FACTS), marker="v", color="tab:red", label="facts")
ax.set_yticks(range(-1, 3), ["facts"] + [n.split(" (")[0] for n in strategies])
ax.set_xlabel("word position in the document")
ax.set_title(f"What a {WIN}-word window keeps")
ax = axes[1]
ax.plot(sizes, [100 * r for r in split_rate], marker="o", label="measured, all sentences")
ax.plot(sizes, [100 * (mean_len - 1) / s for s in sizes], ls="--", label="(mean length - 1) / size")
ax.set_xscale("log", base=2)
ax.set_xlabel("chunk size (words), no overlap")
ax.set_ylabel("% of sentences cut")
ax.set_title("Seams cut sentences")
ax.legend()
ax = axes[2]
offs = np.arange(0, L_NEW)
ax.plot(offs, np.cos(offs * theta[-1]), label="slowest pair, original")
ax.plot(offs, np.cos(offs * scale * theta[-1]), label="slowest pair, interpolated")
ax.axvline(L_TRAIN, color="grey", ls=":", label="training length")
ax.set_xlabel("offset between query and key")
ax.set_ylabel("cos(angle)")
ax.set_title("Rotary angles past the training length")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "context.png", dpi=120)
print("\nSaved output/context.png")
