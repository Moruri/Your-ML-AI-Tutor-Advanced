"""
Lesson 042 - Advanced RAG: chunking, hybrid retrieval and reranking

Retrieval-augmented generation (RAG) answers a question by first fetching the
passages most likely to contain the answer, then writing the answer from
them. The simple version (split the documents into equal pieces, embed them,
take the nearest few) works in a demo and fails in quiet, specific ways.
Today we build it properly, piece by piece, on a small handbook.

  1. Chunking: equal-sized windows against chunks that follow the document's
     own structure and carry their headings with them.
  2. Two retrievers: BM25 (exact words, weighted by rarity) and an embedding
     search (meaning, blurred). What each one gets right and wrong.
  3. Hybrid retrieval: combine the two rankings with reciprocal rank fusion.
  4. Reranking: look at the query and each candidate together, carefully,
     and reorder the top few.
  5. The whole pipeline, naive against advanced, on twelve questions: where
     naive RAG fails, and why.

No language model and no embedding model are downloaded. The embedding is a
small stand-in: words that mean similar things were given nearby vectors, the
way a trained model learns them from billions of sentences. The "generator"
is extractive: it returns the best-matching sentence from the retrieved
chunks. Both are honest about the behaviour that matters here, and both are
short enough to read.

Run it with (inside your venv):

    python lesson.py

Read it alongside README.md in this folder. Each numbered section here matches
a numbered section there. It reads `handbook.md` from this folder and saves
`output/rag.png` (ignored by git). It needs only the standard library, numpy
and matplotlib, downloads nothing, and runs in about a second on a laptop CPU.
"""

import re
import zlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)
DOC = (HERE / "handbook.md").read_text()


def show(label, value):
    print(f"  {label:<54} -> {value}")


STOP = set("""a an the and or of to in on at for from by with is are be was were it its this that
these those i my me you your we our us do does did can could should would will how what when where
which who why if then than there their they them so as not no any all each up out into about after
before while until just have has had get got per one same more less""".split())


def tokens(text):
    """Lower-case words, keeping codes like e-71 and numbers like 14000 whole."""
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    return [t for t in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text) if t not in STOP]


# ---------------------------------------------------------------------------
# 1. Chunking
# Naive: strip the formatting and cut the text into windows of WINDOW words.
# Structured: one chunk per section (the smallest heading level), with the
# heading path written at the top of the chunk, so it travels with the text.
# ---------------------------------------------------------------------------
WINDOW = 40


def fixed_chunks(doc, size=WINDOW):
    words = re.sub(r"^#+\s*", "", doc, flags=re.M).split()
    return [{"title": f"words {i}-{min(i + size, len(words)) - 1}", "text": " ".join(words[i:i + size])}
            for i in range(0, len(words), size)]


def structured_chunks(doc):
    chunks, path, body = [], [], []

    def flush():
        text = " ".join(body).strip()
        if text and len(path) > 1:
            chunks.append({"title": " > ".join(path[1:]), "text": " > ".join(path[1:]) + ". " + text, "heading": True})
        body.clear()

    for line in doc.splitlines():
        m = re.match(r"^(#+)\s+(.*)", line)
        if m:
            flush()
            level = len(m[1])
            path = path[:level - 1] + [m[2]]
        elif line.strip():
            body.append(line.strip())
    flush()
    return chunks


# Twelve questions, each with a short gold answer that the right passage contains.
QUESTIONS = [
    ("How much does the annual plan cost?", "14000"),
    ("How long do I have to report damage on an annual plan?", "72 hours"),
    ("How long do I have to report damage on the monthly plan?", "24 hours"),
    ("I was charged twice for one ride. How do I get my money back?", "open help, then billing"),
    ("What does E-71 on the dock screen mean?", "payment failed"),
    ("The dock shows E-17. What should I do?", "push the bike fully"),
    ("Can I ride an e-bike through a flooded road?", "15 cm"),
    ("How far can an e-bike go on one charge?", "40 km"),
    ("Can I cancel my monthly plan?", "before your renewal date"),
    ("What is the longest ride included in the monthly plan?", "45 minutes"),
    ("Can kids use Mji Bikes?", "16 years"),
    ("How much does each minute cost on pay as you go?", "kes 5 per minute"),
]


def norm(text):
    return re.sub(r"(?<=\d),(?=\d)", "", text.lower())


def gold_ids(chunks, answer):
    return {i for i, c in enumerate(chunks) if answer in norm(c["text"])}


FIXED = fixed_chunks(DOC)
STRUCT = structured_chunks(DOC)
print("1. Chunking")
show("words in the handbook", len(DOC.split()))
show(f"fixed chunks ({WINDOW} words each)", len(FIXED))
show("structured chunks (one per section)", len(STRUCT))
split = [g for _, g in QUESTIONS if not gold_ids(FIXED, g)]
show("gold answers cut in two by the fixed windows", f"{len(split)}: {split}")
for c in FIXED:
    if "within 72 hours" in c["text"]:
        show("fixed chunk holding '72 hours'", c["text"][:120] + " ...")
for c in STRUCT:
    if "within 72 hours" in c["text"]:
        show("structured chunk holding '72 hours'", c["text"][:120] + " ...")

# ---------------------------------------------------------------------------
# 2. Two retrievers
# BM25 scores exact word matches, rare words counting for more, with a
# saturation term so the tenth repeat of a word adds little, and a length
# normalisation so long chunks don't win just by being long.
#
# The embedding stand-in: each word has a vector. Words in the same meaning
# group share most of their vector (refund ~ reverse ~ money), as a trained
# model's would. Words the model never saw in training (codes like e-71,
# most numbers) get a weak, arbitrary vector: embedding models are famously
# vague about exact identifiers. A text's embedding is the normalised mean of
# its word vectors, compared by cosine similarity.
# ---------------------------------------------------------------------------
class BM25:
    def __init__(self, chunks, k1=1.5, b=0.75):
        self.docs = [tokens(c["text"]) for c in chunks]
        self.k1, self.b = k1, b
        self.avg = np.mean([len(d) for d in self.docs])
        n = len(self.docs)
        df = {}
        for d in self.docs:
            for t in set(d):
                df[t] = df.get(t, 0) + 1
        self.idf = {t: np.log(1 + (n - v + 0.5) / (v + 0.5)) for t, v in df.items()}

    def scores(self, query):
        out = np.zeros(len(self.docs))
        for i, d in enumerate(self.docs):
            for t in set(tokens(query)):
                f = d.count(t)
                if f:
                    out[i] += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avg))
        return out


GROUPS = [
    "refund refunded refunds reverse reversed reimburse money back repay",
    "charged billing bill payment pay paid fare fee fees price cost costs much kes",
    "twice double duplicate error wrong mistake",
    "cancel cancellation cancellations quit stop",
    "damage damaged broken repair crash accident",
    "report tell notify inform",
    "children child kids minors young age aged old teenager parent guardian",
    "flooded flood water standing puddle rain wet waterproof splash-proof",
    "far range distance km kilometres",
    "battery charge charging charged power motor",
    "maximum max limit longest length long minutes hours time within",
    "dock docks station stations slot",
    "offline down unavailable broken-down",
    "annual yearly year twelve months",
    "monthly month renews renewal",
    "ride rides riding trip trips journey riders rider",
    "bike bikes bicycle e-bike e-bikes ebike",
    "lock locked jammed stuck",
    "means mean meaning code codes screen shows display",
    "lost forgot left items property basket",
    "helmet helmets safety",
    "unlock start",
]
SHARED = {"annual": "plan-period", "monthly": "plan-period", "yearly": "plan-period", "month": "plan-period",
          "year": "plan-period"}
DIM = 64


def _vec(key):
    """A fixed random unit vector per key, the same on every run and in any order."""
    v = np.random.default_rng(zlib.crc32(key.encode())).normal(size=DIM)
    return v / np.linalg.norm(v)


WORD_GROUP = {}
for gi, g in enumerate(GROUPS):
    for w in g.split():
        WORD_GROUP.setdefault(w, gi)
_wv = {}


def word_vector(w):
    if w not in _wv:
        if w in WORD_GROUP:
            v = _vec(f"group{WORD_GROUP[w]}") + 0.35 * _vec("own:" + w)
            if w in SHARED:
                v = v + 1.4 * _vec(SHARED[w])     # annual and monthly: nearly the same
        elif re.search(r"\d", w):
            v = 0.25 * _vec("own:" + w)           # identifiers: weak and arbitrary
        else:
            v = 0.8 * _vec("own:" + w)            # ordinary words with their own meaning
        _wv[w] = v
    return _wv[w]


def embed(text):
    toks = tokens(text)
    v = np.sum([word_vector(t) for t in toks], axis=0) if toks else np.zeros(DIM)
    return v / (np.linalg.norm(v) + 1e-12)


class Dense:
    def __init__(self, chunks):
        self.m = np.array([embed(c["text"]) for c in chunks])

    def scores(self, query):
        return self.m @ embed(query)


def ranking(scores):
    return list(np.argsort(-scores, kind="stable"))


print("\n2. Two retrievers (structured chunks)")
bm25, dense = BM25(STRUCT), Dense(STRUCT)
for q in ["What does E-71 on the dock screen mean?", "Can kids use Mji Bikes?"]:
    print(f"    {q}")
    for name, r in [("BM25", bm25), ("embedding", dense)]:
        top = ranking(r.scores(q))[:3]
        s = r.scores(q)
        print(f"      {name:<10} " + " | ".join(f"{STRUCT[i]['title']} ({s[i]:.2f})" for i in top))
show("cosine(annual plan, monthly plan)", f"{embed('annual plan') @ embed('monthly plan'):.2f}")
show("cosine(E-71, E-17)", f"{embed('code E-71') @ embed('code E-17'):.2f}")
show("cosine(money back, refund)", f"{embed('money back') @ embed('refund'):.2f}")

# ---------------------------------------------------------------------------
# 3. Hybrid retrieval: reciprocal rank fusion
# Scores from BM25 and cosine similarity live on different scales, so we
# don't add them. We add 1 / (K + rank) from each ranking instead. A chunk
# near the top of either list ends up near the top of the fused one.
# ---------------------------------------------------------------------------
RRF_K = 60


def hybrid_scores(query, retrievers):
    rankings = [ranking(r.scores(query)) for r in retrievers]
    total = np.zeros(len(rankings[0]))
    for order in rankings:
        for rank, i in enumerate(order):
            total[i] += 1 / (RRF_K + rank + 1)
    return total


print("\n3. Hybrid retrieval: reciprocal rank fusion")
Q71 = "What does E-71 on the dock screen mean?"
fused = hybrid_scores(Q71, [bm25, dense])
rb, rd = ranking(bm25.scores(Q71)), ranking(dense.scores(Q71))
print(f"    {'chunk':<28} {'BM25 rank':>9} {'emb. rank':>9} {'RRF score':>10}")
for i in ranking(fused)[:4]:
    print(f"    {STRUCT[i]['title']:<28} {rb.index(i) + 1:>9} {rd.index(i) + 1:>9} {fused[i]:>10.5f}")

# ---------------------------------------------------------------------------
# 4. Reranking
# A reranker reads the query and one candidate together and scores how well
# that candidate answers that query. Real ones are cross-encoder models: far
# more accurate than comparing two separately made vectors, and far too slow
# to run on every chunk, so they only see the top few. Our stand-in does the
# same kind of joint, term-by-term reading: each query word must be matched
# in the chunk, exactly (full credit, weighted by rarity) or by a word of the
# same meaning (part credit, weighted by how rare that meaning is); words in
# the chunk's heading count extra; and query word pairs that appear side by
# side earn a bonus.
# ---------------------------------------------------------------------------
class Reranker:
    def __init__(self, chunks):
        self.chunks = chunks
        self.idf = BM25(chunks).idf
        n, df = len(chunks), {}
        for c in chunks:
            for gi in {WORD_GROUP.get(t) for t in tokens(c["text"])} - {None}:
                df[gi] = df.get(gi, 0) + 1
        self.group_idf = {gi: np.log(1 + (n - v + 0.5) / (v + 0.5)) for gi, v in df.items()}

    def score(self, query, i):
        q = tokens(query)
        body = tokens(self.chunks[i]["text"])
        head = set(tokens(self.chunks[i]["title"]))
        groups = {WORD_GROUP.get(t) for t in body} - {None}
        s = 0.0
        for t in q:
            w = self.idf.get(t, 2.0)
            if t in body:
                s += w * (1.5 if t in head else 1.0)
            elif WORD_GROUP.get(t) in groups:              # same meaning, different word:
                s += 0.7 * self.group_idf[WORD_GROUP[t]]   # credit by how rare the meaning is
        pairs = set(zip(body, body[1:]))
        s += sum(1.0 for p in zip(q, q[1:]) if p in pairs)
        return s

    def rerank(self, query, candidates):
        return sorted(candidates, key=lambda i: -self.score(query, i))


print("\n4. Reranking the fused top 4")
rr = Reranker(STRUCT)
for i in rr.rerank(Q71, ranking(fused)[:4]):
    show(STRUCT[i]["title"], f"{rr.score(Q71, i):.2f}")

# ---------------------------------------------------------------------------
# The generator stand-in: extractive. It reads the top chunks (a real model
# sees them as context), splits them into sentences, and returns the
# sentence that best matches the question. The chunk text it reads includes
# whatever headings the chunk carries.
# ---------------------------------------------------------------------------
def generate(query, chunks, ids):
    q = set(tokens(query))
    qg = {WORD_GROUP.get(t) for t in q} - {None}
    best, best_s = "", -1.0
    for rank, i in enumerate(ids):
        head = set(tokens(chunks[i]["title"])) if chunks[i].get("heading") else set()
        text = chunks[i]["text"]
        if head:
            text = text[len(chunks[i]["title"]) + 2:]      # the heading is context, not an answer
        for sent in re.split(r"(?<=[.;])\s+", text):
            st = set(tokens(sent)) | head
            s = len(q & st) + 0.5 * len(qg & ({WORD_GROUP.get(t) for t in st} - {None})) - 0.01 * rank
            if s > best_s:
                best, best_s = sent, s
    return best


# ---------------------------------------------------------------------------
# 5. The whole pipeline, naive against advanced
# Recall@k: did the right chunk make the top k? Answer: does the generated
# sentence contain the gold answer?
# ---------------------------------------------------------------------------
def pipeline(chunks, method, k=3, rerank=False, pool=8):
    b, d = BM25(chunks), Dense(chunks)
    rr = Reranker(chunks)

    def retrieve(q):
        s = {"bm25": lambda: b.scores(q), "embedding": lambda: d.scores(q),
             "hybrid": lambda: hybrid_scores(q, [b, d])}[method]()
        top = ranking(s)[:pool if rerank else k]
        return rr.rerank(q, top)[:k] if rerank else top
    return retrieve


SETUPS = [
    ("naive: fixed chunks, embedding", FIXED, "embedding", False),
    ("fixed chunks, hybrid", FIXED, "hybrid", False),
    ("structured, embedding", STRUCT, "embedding", False),
    ("structured, BM25", STRUCT, "bm25", False),
    ("structured, hybrid", STRUCT, "hybrid", False),
    ("advanced: structured, hybrid, rerank", STRUCT, "hybrid", True),
]
print("\n5. Twelve questions, six pipelines")
print(f"    {'pipeline':<38} {'recall@1':>8} {'recall@3':>8} {'MRR':>5} {'answers':>8}")
summary, answers = [], {}
for name, chunks, method, rer in SETUPS:
    retrieve = pipeline(chunks, method, k=3, rerank=rer)
    r1 = r3 = ok = 0
    rr_sum = 0.0
    full = pipeline(chunks, method, k=len(chunks), rerank=rer, pool=len(chunks))
    for q, gold in QUESTIONS:
        ids = retrieve(q)
        g = gold_ids(chunks, gold)
        rr_sum += 1 / (1 + min(full(q).index(i) for i in g)) if g else 0.0
        r1 += ids[0] in g
        r3 += bool(g & set(ids))
        a = generate(q, chunks, ids)
        ok += gold in norm(a)
        answers[(name, q)] = a
    n = len(QUESTIONS)
    summary.append((name, r1 / n, r3 / n, ok / n))
    print(f"    {name:<38} {r1:>5}/{n} {r3:>5}/{n} {rr_sum / n:>5.2f} {ok:>5}/{n}")

naive, adv = SETUPS[0][0], SETUPS[-1][0]
print("\n    Where naive RAG went wrong:")
for q, gold in QUESTIONS:
    a_n, a_a = answers[(naive, q)], answers[(adv, q)]
    if gold not in norm(a_n):
        print(f"    Q: {q}")
        print(f"       naive    : {a_n}")
        print(f"       advanced : {a_a}  [{'right' if gold in norm(a_a) else 'wrong'}]")

print("\n    Where the advanced pipeline still went wrong:")
best = pipeline(STRUCT, "hybrid", k=3, rerank=True)
for q, gold in QUESTIONS:
    if gold not in norm(answers[(adv, q)]):
        print(f"    Q: {q}")
        print(f"       retrieved first : {STRUCT[best(q)[0]]['title']}  (gold answer is in it: "
              f"{'yes' if best(q)[0] in gold_ids(STRUCT, gold) else 'no'})")
        print(f"       answer          : {answers[(adv, q)]}")

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 4.2))
x = np.arange(len(summary))
w = 0.27
for j, (lab, col) in enumerate([("recall@1", "tab:blue"), ("recall@3", "tab:cyan"), ("answer correct", "tab:green")]):
    ax.bar(x + (j - 1) * w, [s[j + 1] for s in summary], w, label=lab, color=col)
ax.set_xticks(x, [s[0].replace(": ", ":\n").replace(", ", ",\n", 1) for s in summary], fontsize=7)
ax.set_ylim(0, 1.05)
ax.set_ylabel(f"share of {len(QUESTIONS)} questions")
ax.set_title("Same handbook, same questions, six ways to retrieve")
ax.legend(fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(OUT / "rag.png", dpi=120)
print("\nSaved output/rag.png")

