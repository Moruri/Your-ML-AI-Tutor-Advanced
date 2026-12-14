"""
Lesson 043 - Evaluating retrieval and grounded generation

Lesson 042 built a careful RAG pipeline and scored it on twelve questions.
Those twelve were written while the pipeline was being built, and a single
"answers" number mixed up two different jobs. Today we evaluate properly:

  1. An evaluation set worth the name: questions in labelled slices, gold
     labels by section (not by answer string), questions the handbook can't
     answer, and a split between questions we tuned on and questions we didn't.
  2. Retrieval, measured on its own: recall@k and MRR, overall and by slice.
  3. Generation, measured on its own: hand each generator the right passage
     and score correctness and faithfulness (is every claim in the answer
     backed by the context?). And check the faithfulness checker itself.
  4. End to end, and who to blame: every answer sorted into retrieval's fault
     or generation's fault, plus how often the system knows when to say
     "the handbook doesn't say".
  5. How sure are we? Confidence intervals, a paired comparison, and the gap
     between the questions we tuned on and the ones we didn't.

The retrievers are lesson 042's, compressed. Three generator stand-ins: 042's
extractive one; a grounded one that answers in two sentences and abstains
when the context doesn't cover the question; and a "memory-prone" one that,
like a real language model, sometimes answers from what it learned in
training (here: last year's handbook) instead of from the context.

Run it with (inside your venv):

    python lesson.py

Read it alongside README.md in this folder. Each numbered section here matches
a numbered section there. It reads lesson 042's `handbook.md` (or a copy next
to this script) and saves `output/eval.png` (ignored by git). It needs only the
standard library, numpy and matplotlib, downloads nothing, and runs in about
a second on a laptop CPU.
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
HANDBOOK = HERE / "handbook.md"
if not HANDBOOK.exists():
    HANDBOOK = HERE.parent / "lesson-042-advanced-rag-chunking-hybrid-retrieval-and-reranking" / "handbook.md"
DOC = HANDBOOK.read_text()


def show(label, value):
    print(f"  {label:<54} -> {value}")


# ---------------------------------------------------------------------------
# Lesson 042's pieces, compressed: tokens, structured chunks, BM25, the
# embedding stand-in, reciprocal rank fusion and the reranker.
# ---------------------------------------------------------------------------
STOP = set("""a an the and or of to in on at for from by with is are be was were it its this that
these those i my me you your we our us do does did can could should would will how what when where
which who why if then than there their they them so as not no any all each up out into about after
before while until just have has had get got per one same more less""".split())


def tokens(text):
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    return [t for t in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text) if t not in STOP]


def norm(text):
    return re.sub(r"(?<=\d),(?=\d)", "", text.lower())


def structured_chunks(doc):
    chunks, path, body = [], [], []

    def flush():
        text = " ".join(body).strip()
        if text and len(path) > 1:
            chunks.append({"title": " > ".join(path[1:]), "text": " > ".join(path[1:]) + ". " + text})
        body.clear()

    for line in doc.splitlines():
        m = re.match(r"^(#+)\s+(.*)", line)
        if m:
            flush()
            path = path[:len(m[1]) - 1] + [m[2]]
        elif line.strip():
            body.append(line.strip())
    flush()
    return chunks


class BM25:
    def __init__(self, chunks, k1=1.5, b=0.75):
        self.docs = [tokens(c["text"]) for c in chunks]
        self.k1, self.b = k1, b
        self.avg = np.mean([len(d) for d in self.docs])
        n, df = len(self.docs), {}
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
WORD_GROUP = {}
for gi, g in enumerate(GROUPS):
    for w in g.split():
        WORD_GROUP.setdefault(w, gi)
_wv = {}


def _vec(key):
    v = np.random.default_rng(zlib.crc32(key.encode())).normal(size=DIM)
    return v / np.linalg.norm(v)


def word_vector(w):
    if w not in _wv:
        if w in WORD_GROUP:
            v = _vec(f"group{WORD_GROUP[w]}") + 0.35 * _vec("own:" + w)
            if w in SHARED:
                v = v + 1.4 * _vec(SHARED[w])
        elif re.search(r"\d", w):
            v = 0.25 * _vec("own:" + w)
        else:
            v = 0.8 * _vec("own:" + w)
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


def hybrid_scores(query, retrievers, k=60):
    total = None
    for r in retrievers:
        order = ranking(r.scores(query))
        total = np.zeros(len(order)) if total is None else total
        for rank, i in enumerate(order):
            total[i] += 1 / (k + rank + 1)
    return total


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
            if t in body:
                s += self.idf.get(t, 2.0) * (1.5 if t in head else 1.0)
            elif WORD_GROUP.get(t) in groups:
                s += 0.7 * self.group_idf[WORD_GROUP[t]]
        pairs = set(zip(body, body[1:]))
        return s + sum(1.0 for p in zip(q, q[1:]) if p in pairs)

    def rerank(self, query, candidates):
        return sorted(candidates, key=lambda i: -self.score(query, i))


def make_retriever(chunks, method, pool=8):
    """Returns retrieve(query) -> every chunk id, best first."""
    b, d, rr = BM25(chunks), Dense(chunks), Reranker(chunks)

    def retrieve(q):
        s = {"bm25": lambda: b.scores(q), "embedding": lambda: d.scores(q),
             "hybrid": lambda: hybrid_scores(q, [b, d]), "hybrid + rerank": lambda: hybrid_scores(q, [b, d])}[method]()
        order = ranking(s)
        return rr.rerank(q, order[:pool]) + order[pool:] if method == "hybrid + rerank" else order
    return retrieve


CHUNKS = structured_chunks(DOC)
TITLES = [c["title"] for c in CHUNKS]

# ---------------------------------------------------------------------------
# 1. An evaluation set worth the name
# Each item: question, the section(s) that answer it (empty if the handbook
# can't), the facts a correct answer must contain, a slice, and a split.
# "dev" is what we looked at while building (lesson 042's twelve plus four
# more); "test" was written separately and is scored once, at the end.
# ---------------------------------------------------------------------------
PAYG, MONTHLY, ANNUAL = "Plans > Pay as you go", "Plans > Monthly plan", "Plans > Annual plan"
BILL, EBIKE, WHO, LOST = "Billing problems", "Riding an e-bike", "Who can ride", "Lost property"
E17, E23, E71 = "Dock screen codes > E-17", "Dock screen codes > E-23", "Dock screen codes > E-71"

EVAL = [
    # dev: lesson 042's twelve, plus four written while building today's pipeline
    ("How much does the annual plan cost?", [ANNUAL], ["14000"], "direct", "dev"),
    ("How long do I have to report damage on an annual plan?", [ANNUAL], ["72 hours"], "sibling", "dev"),
    ("How long do I have to report damage on the monthly plan?", [MONTHLY], ["24 hours"], "sibling", "dev"),
    ("I was charged twice for one ride. How do I get my money back?", [BILL], ["open help, then billing"], "paraphrase", "dev"),
    ("What does E-71 on the dock screen mean?", [E71], ["payment failed"], "identifier", "dev"),
    ("The dock shows E-17. What should I do?", [E17], ["push the bike fully"], "identifier", "dev"),
    ("Can I ride an e-bike through a flooded road?", [EBIKE], ["15 cm"], "paraphrase", "dev"),
    ("How far can an e-bike go on one charge?", [EBIKE], ["40 km"], "direct", "dev"),
    ("Can I cancel my monthly plan?", [MONTHLY], ["before your renewal date"], "direct", "dev"),
    ("What is the longest ride included in the monthly plan?", [MONTHLY], ["45 minutes"], "sibling", "dev"),
    ("Can kids use Mji Bikes?", [WHO], ["16 years"], "paraphrase", "dev"),
    ("How much does each minute cost on pay as you go?", [PAYG], ["kes 5 per minute"], "direct", "dev"),
    ("Is there a student discount?", [], [], "unanswerable", "dev"),
    ("What does E-55 on the screen mean?", [], [], "unanswerable", "dev"),
    ("Is there a family plan?", [], [], "unanswerable", "dev"),
    ("Can I pay with a credit card?", [], [], "unanswerable", "dev"),
    ("How much does it cost to unlock a bike?", [PAYG], ["kes 50"], "direct", "dev"),
    ("Where do lost items go?", [LOST], ["nearest staffed dock"], "direct", "dev"),
    # test: written separately, scored once
    ("How much is the monthly plan?", [MONTHLY], ["1500"], "direct", "test"),
    ("How long are items kept at lost property?", [LOST], ["14 days"], "direct", "test"),
    ("When should I return an e-bike to a charging dock?", [EBIKE], ["15 percent"], "direct", "test"),
    ("How long does a refund for a double charge take?", [BILL], ["5 working days"], "direct", "test"),
    ("My daughter is 17. Can she accept the terms herself?", [WHO], ["parent or guardian"], "paraphrase", "test"),
    ("I forgot my bag in the bike basket. Where can I find it?", [LOST], ["nearest staffed dock"], "paraphrase", "test"),
    ("Do I need to phone anyone about a wrong fare?", [BILL], ["do not need to call"], "paraphrase", "test"),
    ("Where can I borrow a helmet?", [WHO], ["free to borrow"], "paraphrase", "test"),
    ("Is the e-bike motor waterproof?", [EBIKE], ["splash-proof"], "paraphrase", "test"),
    ("What does E-23 mean?", [E23], ["dock is offline"], "identifier", "test"),
    ("The screen says E-71. Will the bike unlock?", [E71], ["stays locked"], "identifier", "test"),
    ("E-17 won't go away. What now?", [E17], ["next free slot"], "identifier", "test"),
    ("Am I charged extra minutes if the dock shows E-23?", [E23], ["not charged"], "identifier", "test"),
    ("What is the longest included ride on the annual plan?", [ANNUAL], ["60 minutes"], "sibling", "test"),
    ("Can I get a refund if I cancel the annual plan in the first month?", [ANNUAL], ["pro-rated refund"], "sibling", "test"),
    ("Which plan includes longer rides, monthly or annual?", [MONTHLY, ANNUAL], ["45 minutes", "60 minutes"], "two-section", "test"),
    ("How much does a 20-minute pay-as-you-go ride cost in total?", [PAYG], ["150"], "two-section", "test"),
    ("Can I get my money back for a yearly membership?", [ANNUAL], ["pro-rated refund"], "sibling", "test"),
    ("Where do I leave the bike when a dock is down?", [E23], ["neighbouring dock"], "paraphrase", "test"),
    ("refnd for a duble charge?", [BILL], ["5 working days"], "messy", "test"),
    ("what happens if i ride through deep puddles", [EBIKE], ["15 cm"], "messy", "test"),
    ("my ebike battery is almost flat what do i do", [EBIKE], ["15 percent"], "messy", "test"),
    ("bike wont unlock and screen says payment failed", [E71], ["retry"], "messy", "test"),
    ("Can I take my dog on a bike?", [], [], "unanswerable", "test"),
    ("What time do staffed docks open?", [], [], "unanswerable", "test"),
    ("How do I report a stolen bike?", [], [], "unanswerable", "test"),
    ("What does E-42 on the dock mean?", [], [], "unanswerable", "test"),
]
assert all(t in TITLES for _, gold, _, _, _ in EVAL for t in gold)
SLICES = ["direct", "paraphrase", "identifier", "sibling", "two-section", "messy", "unanswerable"]

print("1. An evaluation set worth the name")
for split in ["dev", "test"]:
    items = [e for e in EVAL if e[4] == split]
    show(f"{split}: questions", f"{len(items)}  (" + ", ".join(
        f"{s} {sum(e[3] == s for e in items)}" for s in SLICES if any(e[3] == s for e in items)) + ")")
# Why label by section and not by "does the chunk contain the answer string"?
clash = [(f, gold, [TITLES[i] for i, c in enumerate(CHUNKS) if f in norm(c["text"])])
         for q, gold, facts, _, _ in EVAL for f in facts
         if any(f in norm(c["text"]) and c["title"] not in gold for c in CHUNKS)]
for f, gold, where in clash:
    show(f"'{f}' (gold section: {gold[0]}) is a substring of", " | ".join(where))

# ---------------------------------------------------------------------------
# 2. Retrieval, measured on its own
# recall@k: share of the gold sections that made the top k. MRR: 1 / rank of
# the first gold section. Only for questions that have an answer.
# ---------------------------------------------------------------------------
RETRIEVERS = {m: make_retriever(CHUNKS, m) for m in ["bm25", "embedding", "hybrid", "hybrid + rerank"]}


def retrieval_scores(order, gold):
    g = {TITLES.index(t) for t in gold}
    first = min(order.index(i) for i in g)
    return len(g & set(order[:1])) / len(g), len(g & set(order[:3])) / len(g), 1 / (first + 1)


print("\n2. Retrieval, measured on its own (all answerable questions, dev and test)")
answerable = [e for e in EVAL if e[1]]
print(f"    {'retriever':<18} {'recall@1':>8} {'recall@3':>8} {'MRR':>6}")
by_slice = {}
for name, retrieve in RETRIEVERS.items():
    rows = [retrieval_scores(retrieve(q), gold) for q, gold, _, _, _ in answerable]
    r1, r3, mrr = np.mean(rows, axis=0)
    print(f"    {name:<18} {r1:>8.2f} {r3:>8.2f} {mrr:>6.2f}")
    for s in SLICES[:-1]:
        by_slice[(name, s)] = np.mean([r[1] for r, e in zip(rows, answerable) if e[3] == s])
print(f"\n    recall@3 by slice     " + " ".join(f"{s:>11}" for s in SLICES[:-1]))
for name in RETRIEVERS:
    print(f"    {name:<21} " + " ".join(f"{by_slice[(name, s)]:>11.2f}" for s in SLICES[:-1]))
best = RETRIEVERS["hybrid + rerank"]
print("\n    Misses at 3 for hybrid + rerank:")
for q, gold, _, s, _ in answerable:
    top = best(q)[:3]
    if not {TITLES.index(t) for t in gold} <= set(top):
        print(f"    [{s}] {q}\n        top 3: {' | '.join(TITLES[i] for i in top)}")

# ---------------------------------------------------------------------------
# Three generators. Each gets the question and the ids of the chunks it may
# read, and returns an answer string.
# ---------------------------------------------------------------------------
ABSTAIN = "The handbook doesn't say. I'll pass you to a person."


def body_of(i):
    return CHUNKS[i]["text"][len(CHUNKS[i]["title"]) + 2:]


def sentence_score(q, qg, sent, head, rank):
    st = set(tokens(sent)) | head
    return len(q & st) + 0.5 * len(qg & ({WORD_GROUP.get(t) for t in st} - {None})) - 0.01 * rank


def extractive(query, ids):
    """Lesson 042's generator: the single best-matching sentence."""
    q = set(tokens(query))
    qg = {WORD_GROUP.get(t) for t in q} - {None}
    best, best_s = "", -1.0
    for rank, i in enumerate(ids):
        head = set(tokens(CHUNKS[i]["title"]))
        for sent in re.split(r"(?<=[.;])\s+", body_of(i)):
            s = sentence_score(q, qg, sent, head, rank)
            if s > best_s:
                best, best_s = sent, s
    return best


TAU = 0.45  # chosen on dev in section 4
IDF = BM25(CHUNKS).idf          # rare words count for more when we ask "is the question covered?"
MAX_IDF = max(IDF.values())     # a word the handbook never uses is as rare as it gets


def grounded(query, ids, tau=None):
    """Best two neighbouring sentences, or abstain if the context doesn't cover
    the question: an identifier in the question that's missing from the
    context, or too little of the question matched."""
    tau = TAU if tau is None else tau
    q = set(tokens(query))
    qg = {WORD_GROUP.get(t) for t in q} - {None}
    ctx = set().union(*(tokens(CHUNKS[i]["text"]) for i in ids))
    if any(re.search(r"\d", t) and t not in ctx for t in q):
        return ABSTAIN
    best, best_s = "", -1.0
    for rank, i in enumerate(ids):
        head = set(tokens(CHUNKS[i]["title"]))
        sents = re.split(r"(?<=\.)\s+", body_of(i))
        for j in range(len(sents)):
            s = sentence_score(q, qg, sents[j], head, rank)
            if s > best_s:
                best, best_s = " ".join(sents[j:j + 2]), s
    ctx_groups = {WORD_GROUP.get(c) for c in ctx} - {None}
    w = {t: IDF.get(t, MAX_IDF) for t in q}
    covered = sum(w[t] for t in q if t in ctx or WORD_GROUP.get(t) in ctx_groups)
    return best if covered / max(sum(w.values()), 1e-9) >= tau else ABSTAIN


# What a model "remembers" from pre-training: last year's handbook, plus a
# couple of confident inventions. It uses memory when the question matches.
MEMORY = [
    ({"annual", "cost"}, "The annual plan costs KES 12,000 a year."),
    ({"annual", "refund"}, "The annual plan can be refunded after the first 30 days."),
    ({"damage"}, "Report any damage in the app within 48 hours."),
    ({"kids"}, "Riders must be at least 18 years old."),
    ({"unlock"}, "Each ride costs KES 50 to unlock."),
    ({"far"}, "E-bikes have a range of about 40 km."),
    ({"student"}, "Students get 20 percent off any plan."),
    ({"staffed", "open"}, "Staffed docks are open from 6 am to 10 pm."),
]


def memory_prone(query, ids):
    q = set(tokens(query))
    qg = {WORD_GROUP.get(t) for t in q} - {None}
    for keys, said in MEMORY:
        if all(k in q or WORD_GROUP.get(k, -1) in qg for k in keys):
            return said
    return extractive(query, ids)


GENERATORS = {"extractive (042)": extractive, "grounded": grounded, "memory-prone": memory_prone}


def has(text, fact):
    """The fact as whole words: '150' must not match inside '1500'."""
    return re.search(r"(?<![\w-])" + re.escape(fact) + r"(?![\w-])", norm(text)) is not None


def correct(answer, facts):
    if not facts:
        return answer == ABSTAIN
    return answer != ABSTAIN and all(has(answer, f) for f in facts)


# ---------------------------------------------------------------------------
# 3. Generation, measured on its own
# Hand every generator the gold sections (perfect retrieval). Whatever goes
# wrong now is the generator's fault.
# Faithfulness: is every sentence in the answer supported by the context?
# Version 1: its numbers appear in the context, and most of its words appear
# in one context sentence. Version 2 adds: that sentence must agree on
# negation ("can" against "cannot").
# ---------------------------------------------------------------------------
NEG = re.compile(r"\b(not|no|never|cannot|can't|don't|won't)\b")


def supported(claim, ids, check_negation):
    ct = set(tokens(claim))
    ctx_tokens = set().union(*(tokens(CHUNKS[i]["text"]) for i in ids)) if ids else set()
    if any(re.search(r"\d", t) and t not in ctx_tokens for t in ct):
        return False
    sents = [s for i in ids for s in re.split(r"(?<=\.)\s+", CHUNKS[i]["text"])]
    if not sents or not ct:
        return False
    best = max(sents, key=lambda s: len(ct & set(tokens(s))))
    head_tokens = set().union(*(tokens(CHUNKS[i]["title"]) for i in ids))
    overlap = len(ct & (set(tokens(best)) | head_tokens)) / len(ct)
    if overlap < 0.7:
        return False
    return not check_negation or bool(NEG.search(claim.lower())) == bool(NEG.search(best.lower()))


def faithful(answer, ids, check_negation=True):
    if answer == ABSTAIN:
        return True
    return all(supported(c, ids, check_negation) for c in re.split(r"(?<=\.)\s+", answer) if c)


print("\n3. Generation, measured on its own (gold sections handed over, answerable questions)")
print(f"    {'generator':<18} {'correct':>8} {'faithful v1':>12} {'faithful v2':>12} {'abstained':>10}")
for name, gen in GENERATORS.items():
    c = f1 = f2 = ab = 0
    for q, gold, facts, _, _ in answerable:
        ids = [TITLES.index(t) for t in gold]
        a = gen(q, ids)
        c += correct(a, facts)
        f1 += faithful(a, ids, False)
        f2 += faithful(a, ids, True)
        ab += a == ABSTAIN
    n = len(answerable)
    print(f"    {name:<18} {c:>5}/{n} {f1:>9}/{n} {f2:>9}/{n} {ab:>7}/{n}")

print("\n    Checking the checker, part 1: memory-prone answers that differ from extractive ones")
for q, gold, facts, _, _ in answerable:
    ids = [TITLES.index(t) for t in gold]
    a = memory_prone(q, ids)
    if a != extractive(q, ids):
        print(f"    {'right' if correct(a, facts) else 'WRONG'}  v1 {'faithful' if faithful(a, ids, False) else 'UNFAITHFUL'}"
              f"  v2 {'faithful' if faithful(a, ids, True) else 'UNFAITHFUL':<10}  {a}")
print("\n    Checking the checker, part 2: verbatim quotes that v2 calls unfaithful")
for q, gold, facts, _, _ in answerable:
    ids = [TITLES.index(t) for t in gold]
    a = extractive(q, ids)
    if not faithful(a, ids, True):
        print(f"    Q: {q}\n       A: {a}")

# ---------------------------------------------------------------------------
# 4. End to end, and who to blame
# Real retrieval (hybrid + rerank, top 3) feeding each generator. For each
# answerable question: did retrieval find the gold section(s) in the top 3,
# and was the answer right? Unanswerable questions: did it abstain?
# ---------------------------------------------------------------------------
def run(gen, items, k=3, **kw):
    out = []
    for q, gold, facts, s, split in items:
        ids = best(q)[:k]
        a = gen(q, ids, **kw)
        hit = bool(gold) and {TITLES.index(t) for t in gold} <= set(ids)
        out.append({"q": q, "a": a, "hit": hit, "ok": correct(a, facts), "faith": faithful(a, ids),
                    "abst": a == ABSTAIN, "answerable": bool(gold), "slice": s, "split": split})
    return out


print("\n4. End to end (hybrid + rerank, top 3), all questions")
print(f"    {'':<18} {'':>6}   {'answerable':-^44}   {'unanswerable':-^12}")
print(f"    {'generator':<18} {'right':>6}   {'right':>6} {'gen. fault':>10} {'ret. fault':>10} {'abstained':>9}"
      f" {'unfaithful':>10}   {'abstained':>12}")
results = {}
for name, gen in GENERATORS.items():
    r = results[name] = run(gen, EVAL)
    A = [x for x in r if x["answerable"]]
    U = [x for x in r if not x["answerable"]]
    wrong = lambda hit: sum(x["hit"] == hit and not x["ok"] and not x["abst"] for x in A)
    print(f"    {name:<18} {sum(x['ok'] for x in r):>3}/{len(r)}   {sum(x['ok'] for x in A):>6} {wrong(True):>10}"
          f" {wrong(False):>10} {sum(x['abst'] for x in A):>9} {sum(not x['faith'] for x in A):>10}"
          f"   {sum(x['abst'] for x in U):>9}/{len(U)}")
print("\n    Every question the grounded generator didn't get right:")
for x in results["grounded"]:
    if not x["ok"]:
        why = ("answered, but there was nothing to answer" if not x["answerable"] else
               "abstained" if x["abst"] else "retrieval missed" if not x["hit"] else "retrieved, answered wrong")
        print(f"    [{x['slice']}] {x['q']}\n        {why}: {x['a'][:100]}")
print("\n    What memory-prone said when the handbook has no answer, and was marked unfaithful:")
for x in results["memory-prone"]:
    if not x["answerable"] and not x["faith"]:
        print(f"    {x['q']:<40} -> {x['a']}")

print("\n    Choosing the abstention threshold on dev (grounded generator)")
print(f"    {'tau':>5} {'answerable right':>17} {'answerable abstained':>21} {'unanswerable abstained':>23}")
dev = [e for e in EVAL if e[4] == "dev"]
for tau in [0.0, 0.3, 0.4, 0.45, 0.5, 0.6, 0.7]:
    r = run(grounded, dev, tau=tau)
    A = [x for x in r if x["answerable"]]
    U = [x for x in r if not x["answerable"]]
    print(f"    {tau:>5.2f} {sum(x['ok'] for x in A):>14}/{len(A)} {sum(x['abst'] for x in A):>18}/{len(A)}"
          f" {sum(x['abst'] for x in U):>20}/{len(U)}")

# ---------------------------------------------------------------------------
# 5. How sure are we?
# A percentile bootstrap over questions for one system, and a paired bootstrap
# (same resampled questions for both systems) for a difference.
# ---------------------------------------------------------------------------
rng = np.random.default_rng(0)


def boot(x, n=10_000):
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    return np.percentile(x[idx].mean(axis=1), [2.5, 97.5])


print("\n5. How sure are we?")
for name in GENERATORS:
    for split in ["dev", "test"]:
        ok = [x["ok"] for x in results[name] if x["split"] == split]
        lo, hi = boot(ok)
        show(f"{name}: {split} right", f"{sum(ok)}/{len(ok)} = {np.mean(ok):.0%}  [{lo:.0%}, {hi:.0%}]")
g = results["grounded"]
show("grounded: unanswerable abstained, dev | test", " | ".join(
    f"{sum(x['abst'] for x in g if x['split'] == sp and not x['answerable'])}/"
    f"{sum(1 for x in g if x['split'] == sp and not x['answerable'])}" for sp in ["dev", "test"]))
show("grounded: answerable right, dev | test", " | ".join(
    f"{sum(x['ok'] for x in g if x['split'] == sp and x['answerable'])}/"
    f"{sum(1 for x in g if x['split'] == sp and x['answerable'])}" for sp in ["dev", "test"]))
for a, b in [("grounded", "extractive (042)"), ("grounded", "memory-prone")]:
    d = [x["ok"] - y["ok"] for x, y in zip(results[a], results[b]) if x["split"] == "test"]
    lo, hi = boot(d)
    show(f"test: {a} minus {b}", f"{np.mean(d):+.0%}  [{lo:+.0%}, {hi:+.0%}]  "
         f"(differ on {sum(v != 0 for v in d)} of {len(d)})")
ok = [x["ok"] for x in results["grounded"] if x["split"] == "test"]
p = np.mean(ok)
for n in [len(ok), 100, 400]:
    show(f"95% interval half-width at {p:.0%}, n = {n}", f"+-{1.96 * np.sqrt(p * (1 - p) / n):.0%}")

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))
x = np.arange(len(SLICES) - 1)
for j, (name, col) in enumerate(zip(RETRIEVERS, ["tab:orange", "tab:purple", "tab:blue", "tab:green"])):
    ax1.bar(x + (j - 1.5) * 0.2, [by_slice[(name, s)] for s in SLICES[:-1]], 0.2, label=name, color=col)
ax1.set_xticks(x, SLICES[:-1], fontsize=8)
ax1.set_ylim(0, 1.3)
ax1.set_ylabel("recall@3")
ax1.set_title("Retrieval, by slice")
ax1.legend(fontsize=7, loc="upper center", ncol=4)
names = list(GENERATORS)
parts = [
    ("right", "tab:green", lambda x: x["ok"]),
    ("abstained on answerable", "tab:gray", lambda x: x["abst"] and x["answerable"]),
    ("wrong, faithful to context", "tab:orange", lambda x: not x["ok"] and not x["abst"] and x["faith"]),
    ("wrong, not faithful", "tab:red", lambda x: not x["ok"] and not x["abst"] and not x["faith"]),
]
bottom = np.zeros(len(names))
for lab, col, f in parts:
    v = np.array([sum(f(x) for x in results[nm]) for nm in names])
    ax2.bar(names, v, bottom=bottom, label=lab, color=col)
    bottom += v
ax2.set_ylim(0, len(EVAL) * 1.3)
ax2.set_ylabel(f"questions (of {len(EVAL)})")
ax2.set_title("End to end: what happened to each question")
ax2.legend(fontsize=7, loc="upper center", ncol=2)
fig.tight_layout()
fig.savefig(OUT / "eval.png", dpi=120)
print("\nSaved output/eval.png")
