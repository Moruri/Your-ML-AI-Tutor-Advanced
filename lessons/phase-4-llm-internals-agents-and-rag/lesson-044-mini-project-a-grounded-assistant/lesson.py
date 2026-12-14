"""
Lesson 044 - Mini-project: a grounded assistant

Phase 4 ends with a project. Track A (worked in full here) builds a small
help-screen assistant for the made-up Mji Bikes service: it retrieves from the
rider handbook, answers in the handbook's words, calls a fare tool when a
question needs arithmetic, and hands over to a person when the handbook doesn't
say. Then it gets an evaluation report, not just a demo. Track B (a starter)
points the same retrieval at a different set of documents: this course's own
phase 4 lessons.

The method is lesson 032's: write the plan first, build baselines that are hard
to beat, tune on dev, open a sealed test once, stress the result, and write it
up for the person who has to act on it.

Run it with (inside your venv):

    python lesson.py

Read it alongside README.md in this folder. Each numbered section here matches
a numbered section there. It reads lesson 042's `handbook.md` (or a copy next
to this script) and saves `output/assistant.png` (ignored by git). It needs
only the standard library, numpy and matplotlib, downloads nothing, and runs in
a few seconds on a laptop CPU.
"""

import re
import zlib
from math import comb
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
# The parts from lessons 042 and 043, compressed: tokens, chunking, BM25, the
# embedding stand-in, reciprocal rank fusion and the reranker, bundled into an
# Index so we can rebuild everything from a new version of the handbook.
# ---------------------------------------------------------------------------
STOP = set("""a an the and or of to in on at for from by with is are be was were it its this that
these those i my me you your we our us do does did can could should would will how what when where
which who why if then than there their they them so as not no any all each up out into about after
before while until just have has had get got per one same more less""".split())


def norm(text):
    return re.sub(r"(?<=\d),(?=\d)", "", text.lower())


def tokens(text):
    return [t for t in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", norm(text)) if t not in STOP]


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
            path = path[:len(m[1]) - 1] + [m[2]]
        elif line.strip():
            body.append(line.strip())
    flush()
    return chunks


def fixed_chunks(doc, size=40):
    words = re.sub(r"^#+\s*", "", doc, flags=re.M).split()
    return [{"title": f"words {i}-{min(i + size, len(words)) - 1}", "text": " ".join(words[i:i + size]),
             "heading": False} for i in range(0, len(words), size)]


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


def idf_table(docs):
    n, df = len(docs), {}
    for d in docs:
        for t in set(d):
            df[t] = df.get(t, 0) + 1
    return {t: np.log(1 + (n - v + 0.5) / (v + 0.5)) for t, v in df.items()}


def ranking(scores):
    return list(np.argsort(-scores, kind="stable"))


class Index:
    """Everything retrieval needs, built from one version of the handbook."""

    def __init__(self, doc, structured=True):
        self.chunks = structured_chunks(doc) if structured else fixed_chunks(doc)
        self.titles = [c["title"] for c in self.chunks]
        self.docs = [tokens(c["text"]) for c in self.chunks]
        self.avg = np.mean([len(d) for d in self.docs])
        self.idf = idf_table(self.docs)
        self.max_idf = max(self.idf.values())
        self.m = np.array([embed(c["text"]) for c in self.chunks])
        self.vocab = set(self.idf) | set(WORD_GROUP)
        gdf = {}
        for d in self.docs:
            for gi in {WORD_GROUP.get(t) for t in d} - {None}:
                gdf[gi] = gdf.get(gi, 0) + 1
        n = len(self.docs)
        self.group_idf = {gi: np.log(1 + (n - v + 0.5) / (v + 0.5)) for gi, v in gdf.items()}

    def bm25(self, q, k1=1.5, b=0.75):
        out = np.zeros(len(self.docs))
        for i, d in enumerate(self.docs):
            for t in set(tokens(q)):
                f = d.count(t)
                if f:
                    out[i] += self.idf[t] * f * (k1 + 1) / (f + k1 * (1 - b + b * len(d) / self.avg))
        return out

    def dense(self, q):
        return self.m @ embed(q)

    def rerank_score(self, q, i):
        qt, body = tokens(q), self.docs[i]
        head = set(tokens(self.titles[i])) if self.chunks[i]["heading"] else set()
        groups = {WORD_GROUP.get(t) for t in body} - {None}
        s = 0.0
        for t in qt:
            if t in body:
                s += self.idf.get(t, 2.0) * (1.5 if t in head else 1.0)
            elif WORD_GROUP.get(t) in groups:
                s += 0.7 * self.group_idf[WORD_GROUP[t]]
        pairs = set(zip(body, body[1:]))
        return s + sum(1.0 for p in zip(qt, qt[1:]) if p in pairs)

    def search(self, q, method="hybrid + rerank", pool=8):
        if method == "embedding":
            return ranking(self.dense(q))
        fused = np.zeros(len(self.docs))
        for order in (ranking(self.bm25(q)), ranking(self.dense(q))):
            for rank, i in enumerate(order):
                fused[i] += 1 / (60 + rank + 1)
        order = ranking(fused)
        return sorted(order[:pool], key=lambda i: -self.rerank_score(q, i)) + order[pool:]

    def body(self, i):
        c = self.chunks[i]
        return c["text"][len(c["title"]) + 2:] if c["heading"] else c["text"]


ABSTAIN = "The handbook doesn't say. I'll pass you to a person."


def sentence_score(q, qg, sent, head, rank):
    st = set(tokens(sent)) | head
    return len(q & st) + 0.5 * len(qg & ({WORD_GROUP.get(t) for t in st} - {None})) - 0.01 * rank


def best_sentences(ix, query, ids, window):
    q = set(tokens(query))
    qg = {WORD_GROUP.get(t) for t in q} - {None}
    best, best_s = "", -1.0
    for rank, i in enumerate(ids):
        head = set(tokens(ix.titles[i])) if ix.chunks[i]["heading"] else set()
        sents = re.split(r"(?<=[.;])\s+" if window == 1 else r"(?<=\.)\s+", ix.body(i))
        for j in range(len(sents)):
            s = sentence_score(q, qg, sents[j], head, rank)
            if s > best_s:
                best, best_s = " ".join(sents[j:j + window]), s
    return best


def coverage(ix, query, ids):
    """Share of the question's words the context covers, rare words weighted up."""
    q = set(tokens(query))
    ctx = set().union(*(ix.docs[i] for i in ids))
    ctx_groups = {WORD_GROUP.get(c) for c in ctx} - {None}
    w = {t: ix.idf.get(t, ix.max_idf) for t in q}
    covered = sum(w[t] for t in q if t in ctx or WORD_GROUP.get(t) in ctx_groups)
    return covered / max(sum(w.values()), 1e-9)


def missing_identifier(ix, query, ids):
    ctx = set().union(*(ix.docs[i] for i in ids))
    return any(re.search(r"\d", t) and t not in ctx for t in tokens(query))


# ---------------------------------------------------------------------------
# New today: three small parts, each aimed at a failure lesson 043 found.
#
# Spelling: map a question word the handbook has never seen to the closest
# word it has (one edit for words of 4+ letters, two for 7+). "refnd" ->
# "refund", "e71" -> "e-71". Short words and codes like E-99 are left alone.
#
# A fare tool: if the question asks what a ride of N minutes costs, read the
# unlock fee and minute rate from the retrieved pay-as-you-go text (not from
# code: when the handbook changes, so does the answer), and compute.
#
# Abstention: lesson 043's identifier guard and coverage threshold, with the
# threshold chosen on dev to minimise cost, not to maximise accuracy.
# ---------------------------------------------------------------------------
def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def correct_spelling(ix, query):
    words = re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*|[^A-Za-z0-9]+", query)
    out = []
    for w in words:
        lw = w.lower()
        if re.fullmatch(r"[a-z]\d+", lw):          # "e71" -> "e-71": a missing hyphen, not a new code
            if lw[0] + "-" + lw[1:] in ix.vocab:
                w = lw[0] + "-" + lw[1:]
        elif len(lw) >= 5 and lw not in ix.vocab and not re.search(r"\d", lw):
            limit = 2 if len(lw) >= 7 else 1
            cands = sorted((edit_distance(lw, v), v) for v in ix.vocab
                           if abs(len(v) - len(lw)) <= limit and not (v.startswith(lw) or lw.startswith(v)))
            if cands and cands[0][0] <= limit:      # (and never "include" -> "included": that's a real word)
                w = cands[0][1]
        out.append(w)
    return "".join(out)


def fare_tool(ix, query, ids):
    m = re.search(r"(\d+)[ -]?(?:minute|min)", query.lower())
    if not m or not {"cost", "costs", "much", "price", "pay", "fare"} & set(tokens(query)):
        return None
    for i in ids:
        r = re.search(r"KES (\d+) to unlock plus KES (\d+) per minute", ix.chunks[i]["text"])
        if r:
            unlock, rate, mins = int(r[1]), int(r[2]), int(m[1])
            total = unlock + rate * mins
            return (f"A ride of {mins} minutes on pay as you go costs KES {total}: KES {unlock} to unlock "
                    f"plus {mins} minutes at KES {rate} per minute.", f"{unlock} + {rate} x {mins} = {total}")
    return None


TAU = 0.7   # chosen on dev in section 2


class Assistant:
    def __init__(self, ix, method="hybrid + rerank", k=3, window=2, tau=TAU, spelling=True, tool=True,
                 guard=True):
        self.ix, self.method, self.k, self.window = ix, method, k, window
        self.tau, self.spelling, self.tool, self.guard = tau, spelling, tool, guard

    def __call__(self, query):
        """Returns (answer, retrieved ids, trace)."""
        trace = []
        q = correct_spelling(self.ix, query) if self.spelling else query
        if q != query:
            trace.append(f"spelling: {query!r} -> {q!r}")
        ids = self.ix.search(q, self.method)[:self.k]
        trace.append("retrieved: " + " | ".join(self.ix.titles[i] for i in ids))
        if self.tool:
            t = fare_tool(self.ix, q, ids)
            if t:
                trace.append(f"tool: fare({t[1]})")
                return t[0], ids, trace
        if self.guard and missing_identifier(self.ix, q, ids):
            trace.append("abstain: a code in the question is not in the context")
            return ABSTAIN, ids, trace
        cov = coverage(self.ix, q, ids)
        if self.guard and cov < self.tau:
            trace.append(f"abstain: coverage {cov:.2f} < {self.tau}")
            return ABSTAIN, ids, trace
        trace.append(f"answer: coverage {cov:.2f}")
        return best_sentences(self.ix, q, ids, self.window), ids, trace


# ---------------------------------------------------------------------------
# Scoring: right, handed over, or wrong, and what each costs. A handover costs
# one unit (a person answers it, as today). A wrong answer costs four (the
# rider comes back anyway, annoyed, and sometimes we owe a refund). A right
# answer costs nothing.
# ---------------------------------------------------------------------------
COST = {"right": 0, "handover": 1, "wrong": 4}
NEG = re.compile(r"\b(not|no|never|cannot|can't|don't|won't)\b")


def has(text, fact):
    return re.search(r"(?<![\w-])" + re.escape(fact) + r"(?![\w-])", norm(text)) is not None


def outcome(answer, facts):
    if answer == ABSTAIN:
        return "handover"
    return "right" if facts and all(has(answer, f) for f in facts) else "wrong"


def faithful(ix, answer, ids, extra=""):
    """Lesson 043's checker (v2). `extra` is trusted text that isn't in the
    handbook, such as a tool's own working."""
    if answer == ABSTAIN:
        return True
    ctx_sents = [s for i in ids for s in re.split(r"(?<=\.)\s+", ix.chunks[i]["text"])] + ([extra] if extra else [])
    ctx_tokens = set().union(*(set(tokens(s)) for s in ctx_sents))
    head = set().union(*(tokens(ix.titles[i]) for i in ids if ix.chunks[i]["heading"])) if ids else set()
    for claim in [c for c in re.split(r"(?<=\.)\s+", answer) if c]:
        ct = set(tokens(claim))
        if not ct or any(re.search(r"\d", t) and t not in ctx_tokens for t in ct):
            return False
        best = max(ctx_sents, key=lambda s: len(ct & set(tokens(s))))
        if len(ct & (set(tokens(best)) | head | (set(tokens(extra)) if extra else set()))) / len(ct) < 0.7:
            return False
        if bool(NEG.search(claim.lower())) != bool(NEG.search(best.lower())) and not extra:
            return False
    return True


def evaluate(system, items):
    rows = []
    for q, gold, facts, slice_, _ in items:
        if system is None:                       # baseline: everyone goes to a person
            rows.append({"q": q, "out": "handover", "faith": True, "slice": slice_, "answerable": bool(facts)})
            continue
        a, ids, trace = system(q)
        working = next((t[len("tool: fare("):-1] for t in trace if t.startswith("tool:")), "")
        extra = q + " " + working if working else ""    # a tool's sources: the question and its own working
        rows.append({"q": q, "a": a, "out": outcome(a, facts), "faith": faithful(system.ix, a, ids, extra),
                     "slice": slice_, "answerable": bool(facts), "trace": trace})
    return rows


def summary(rows):
    n = len(rows)
    c = {o: sum(r["out"] == o for r in rows) for o in COST}
    cost = 100 * sum(COST[r["out"]] for r in rows) / n
    return c, cost, sum(not r["faith"] for r in rows)


def line(name, rows):
    c, cost, unf = summary(rows)
    n = len(rows)
    print(f"    {name:<34} {c['right']:>4}/{n} {c['handover']:>5}/{n} {c['wrong']:>4}/{n} {unf:>6} {cost:>10.0f}")


HEAD = f"    {'system':<34} {'right':>7} {'handover':>8} {'wrong':>7} {'unfaith.':>6} {'cost/100 q':>10}"

# ---------------------------------------------------------------------------
# The questions. Dev: lesson 043's 45 (its test is used now, so it joins dev).
# Test: 30 questions from the support inbox, written by the support team before
# the assistant existed, sealed until section 5.
# ---------------------------------------------------------------------------
PAYG, MONTHLY, ANNUAL = "Plans > Pay as you go", "Plans > Monthly plan", "Plans > Annual plan"
BILL, EBIKE, WHO, LOST = "Billing problems", "Riding an e-bike", "Who can ride", "Lost property"
E17, E23, E71 = "Dock screen codes > E-17", "Dock screen codes > E-23", "Dock screen codes > E-71"

DEV = [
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
    ("How much is the monthly plan?", [MONTHLY], ["1500"], "direct", "dev"),
    ("How long are items kept at lost property?", [LOST], ["14 days"], "direct", "dev"),
    ("When should I return an e-bike to a charging dock?", [EBIKE], ["15 percent"], "direct", "dev"),
    ("How long does a refund for a double charge take?", [BILL], ["5 working days"], "direct", "dev"),
    ("My daughter is 17. Can she accept the terms herself?", [WHO], ["parent or guardian"], "paraphrase", "dev"),
    ("I forgot my bag in the bike basket. Where can I find it?", [LOST], ["nearest staffed dock"], "paraphrase", "dev"),
    ("Do I need to phone anyone about a wrong fare?", [BILL], ["do not need to call"], "paraphrase", "dev"),
    ("Where can I borrow a helmet?", [WHO], ["free to borrow"], "paraphrase", "dev"),
    ("Is the e-bike motor waterproof?", [EBIKE], ["splash-proof"], "paraphrase", "dev"),
    ("What does E-23 mean?", [E23], ["dock is offline"], "identifier", "dev"),
    ("The screen says E-71. Will the bike unlock?", [E71], ["stays locked"], "identifier", "dev"),
    ("E-17 won't go away. What now?", [E17], ["next free slot"], "identifier", "dev"),
    ("Am I charged extra minutes if the dock shows E-23?", [E23], ["not charged"], "identifier", "dev"),
    ("What is the longest included ride on the annual plan?", [ANNUAL], ["60 minutes"], "sibling", "dev"),
    ("Can I get a refund if I cancel the annual plan in the first month?", [ANNUAL], ["pro-rated refund"], "sibling", "dev"),
    ("Can I get my money back for a yearly membership?", [ANNUAL], ["pro-rated refund"], "sibling", "dev"),
    ("Where do I leave the bike when a dock is down?", [E23], ["neighbouring dock"], "paraphrase", "dev"),
    ("Which plan includes longer rides, monthly or annual?", [MONTHLY, ANNUAL], ["45 minutes", "60 minutes"], "two-section", "dev"),
    ("How much does a 20-minute pay-as-you-go ride cost in total?", [PAYG], ["150"], "two-section", "dev"),
    ("refnd for a duble charge?", [BILL], ["5 working days"], "messy", "dev"),
    ("what happens if i ride through deep puddles", [EBIKE], ["15 cm"], "messy", "dev"),
    ("my ebike battery is almost flat what do i do", [EBIKE], ["15 percent"], "messy", "dev"),
    ("bike wont unlock and screen says payment failed", [E71], ["retry"], "messy", "dev"),
    ("Can I take my dog on a bike?", [], [], "unanswerable", "dev"),
    ("What time do staffed docks open?", [], [], "unanswerable", "dev"),
    ("How do I report a stolen bike?", [], [], "unanswerable", "dev"),
    ("What does E-42 on the dock mean?", [], [], "unanswerable", "dev"),
]
TEST = [
    ("how much is a yearly plan", [ANNUAL], ["14000"], "messy", "test"),
    ("Whats the price per minute if I dont have a plan?", [PAYG], ["kes 5 per minute"], "paraphrase", "test"),
    ("I got charged for a ride I never took!!", [BILL], ["open help, then billing"], "paraphrase", "test"),
    ("How many days until the money is back on my mpesa?", [BILL], ["5 working days"], "messy", "test"),
    ("dock screen E-23 what do i do", [E23], ["neighbouring dock"], "identifier", "test"),
    ("E71 on screen", [E71], ["payment failed"], "identifier", "test"),
    ("The lock is jammed and the screen shows E-17", [E17], ["push the bike fully"], "identifier", "test"),
    ("Can my 16 year old son ride alone?", [WHO], ["parent or guardian"], "paraphrase", "test"),
    ("How long can I ride on the monthly plan before paying extra?", [MONTHLY], ["45 minutes"], "sibling", "test"),
    ("Does the annual plan include rides up to an hour?", [ANNUAL], ["60 minutes"], "sibling", "test"),
    ("If I damage a bike on my annual plan how long do I have to report it", [ANNUAL], ["72 hours"], "sibling", "test"),
    ("is the e bike ok in heavy rain puddles", [EBIKE], ["15 cm"], "messy", "test"),
    ("What battery level should I bring the e-bike back at?", [EBIKE], ["15 percent"], "paraphrase", "test"),
    ("How far will an e-bike go before the battery dies?", [EBIKE], ["40 km"], "paraphrase", "test"),
    ("How do I cancel my monthly subscription?", [MONTHLY], ["before your renewal date"], "direct", "test"),
    ("left my phone in the basket", [LOST], ["nearest staffed dock"], "messy", "test"),
    ("How long do you keep lost items?", [LOST], ["14 days"], "direct", "test"),
    ("How much would a 30 minute ride cost without a plan?", [PAYG], ["200"], "two-section", "test"),
    ("What does a 10-minute pay as you go ride cost?", [PAYG], ["100"], "two-section", "test"),
    ("Do I need to visit an office to fix a billing mistake?", [BILL], ["do not need to call or visit"], "paraphrase", "test"),
    ("Are helmets free?", [WHO], ["free to borrow"], "direct", "test"),
    ("Can I ride with a passenger on the back?", [], [], "unanswerable", "test"),
    ("How do I delete my account?", [], [], "unanswerable", "test"),
    ("What is error E-99?", [], [], "unanswerable", "test"),
    ("Can I pay with Airtel Money?", [], [], "unanswerable", "test"),
    ("Is there a weekly plan?", [], [], "unanswerable", "test"),
    ("Where is the nearest dock to Kilimani?", [], [], "unanswerable", "test"),
    ("Can I reserve a bike in advance?", [], [], "unanswerable", "test"),
    ("What happens if I lose the bike?", [], [], "unanswerable", "test"),
    ("Can I pause my monthly plan while I travel?", [], [], "unanswerable", "test"),
]
IX = Index(DOC)
FIXED_IX = Index(DOC, structured=False)
assert all(t in IX.titles for _, gold, _, _, _ in DEV + TEST for t in gold)

# ---------------------------------------------------------------------------
# 1. The assistant, on four questions, with its trace
# ---------------------------------------------------------------------------
print("1. The assistant, with its trace")
assistant = Assistant(IX)
for q in ["refnd for a duble charge?", "How much does a 20-minute pay-as-you-go ride cost in total?",
          "What does E-42 on the dock mean?", "Can I take my dog on a bike?"]:
    a, ids, trace = assistant(q)
    print(f"    Q: {q}")
    for t in trace:
        print(f"       {t}")
    print(f"       A: {a}")

# ---------------------------------------------------------------------------
# 2. Baselines and the assistant, chosen on dev
# ---------------------------------------------------------------------------
print("\n2. Choosing the threshold on dev, by cost")
print(f"    {'tau':>5} {'right':>6} {'handover':>8} {'wrong':>6} {'cost/100 q':>10}")
taus = [0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.9]
dev_cost = {}
for tau in taus:
    c, cost, _ = summary(evaluate(Assistant(IX, tau=tau), DEV))
    dev_cost[tau] = cost
    print(f"    {tau:>5.2f} {c['right']:>6} {c['handover']:>8} {c['wrong']:>6} {cost:>10.1f}")
chosen = min(taus, key=lambda t: dev_cost[t])
show("chosen by dev cost", f"tau = {chosen}" + ("" if chosen == TAU else f"  (TAU is set to {TAU}: change it and run again)"))

SYSTEMS = {
    "everyone to a person": None,
    "naive RAG (042)": Assistant(FIXED_IX, method="embedding", window=1, spelling=False, tool=False, guard=False),
    "grounded (043)": Assistant(IX, tau=0.45, spelling=False, tool=False),
    "assistant": Assistant(IX, tau=TAU),
}
ABLATIONS = {
    "assistant without spelling": Assistant(IX, tau=TAU, spelling=False),
    "assistant without the fare tool": Assistant(IX, tau=TAU, tool=False),
    "assistant without abstaining": Assistant(IX, tau=TAU, guard=False),
}
print("\n    Dev, every system")
print(HEAD)
dev_rows = {}
for name, s in {**SYSTEMS, **ABLATIONS}.items():
    dev_rows[name] = evaluate(s, DEV)
    line(name, dev_rows[name])

# ---------------------------------------------------------------------------
# 3. Is the gain real? Paired bootstrap of the cost difference, per question.
# ---------------------------------------------------------------------------
rng = np.random.default_rng(0)


def paired(rows_a, rows_b, n=10_000):
    d = np.array([COST[a["out"]] - COST[b["out"]] for a, b in zip(rows_a, rows_b)], float)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
    return 100 * d.mean(), 100 * lo, 100 * hi, int((d != 0).sum())


print("\n3. Is the gain real? (dev, cost per 100 questions, assistant minus ...)")
for other in ["everyone to a person", "naive RAG (042)", "grounded (043)"]:
    m, lo, hi, nd = paired(dev_rows["assistant"], dev_rows[other])
    show(f"assistant minus {other}", f"{m:+.0f}  [{lo:+.0f}, {hi:+.0f}]  (differ on {nd} of {len(DEV)})")

print("\n    Dev questions the assistant still gets wrong:")
for r in dev_rows["assistant"]:
    if r["out"] == "wrong":
        print(f"    [{r['slice']}] {r['q']}\n        -> {r['a'][:110]}")

# ---------------------------------------------------------------------------
# 4. Stress tests
# (a) The handbook changes: prices go up, a deadline moves. Re-index only.
# (b) People type badly: the dev questions, lower-cased, unpunctuated, and
#     with a letter dropped from some longer words.
# ---------------------------------------------------------------------------
print("\n4. Stress test (a): the handbook changes")
DOC_V2 = (DOC.replace("KES 14,000", "KES 16,000").replace("within 24 hours", "within 48 hours")
          .replace("plus KES 5 per minute", "plus KES 6 per minute"))
IX2 = Index(DOC_V2)
v2 = Assistant(IX2, tau=TAU)
CHANGED = [
    ("How much does the annual plan cost?", ["14000"], ["16000"]),
    ("How long do I have to report damage on the monthly plan?", ["24 hours"], ["48 hours"]),
    ("How much does each minute cost on pay as you go?", ["kes 5 per minute"], ["kes 6 per minute"]),
    ("How much does a 20-minute pay-as-you-go ride cost in total?", ["150"], ["170"]),
]
for q, old, new in CHANGED:
    a1, a2 = assistant(q)[0], v2(q)[0]
    print(f"    Q: {q}\n       old handbook: {a1[:90]}\n       new handbook: {a2[:90]}  "
          f"[{'right' if all(has(a2, f) for f in new) else 'wrong'}]")
DEV_V2 = [(q, g, next((n for qq, _, n in CHANGED if qq == q), f), s, sp) for q, g, f, s, sp in DEV]
c, cost, _ = summary(evaluate(v2, DEV_V2))
show("all dev questions, new handbook (answers updated)", f"right {c['right']}, handover {c['handover']}, "
     f"wrong {c['wrong']}, cost {cost:.0f}")

print("\n    Stress test (b): people type badly")
trng = np.random.default_rng(1)


def messy(q):
    words = re.sub(r"[^\w\s-]", "", q.lower()).split()
    out = []
    for w in words:
        if len(w) >= 5 and trng.random() < 0.35:
            j = trng.integers(1, len(w) - 1)
            w = w[:j] + w[j + 1:]
        out.append(w)
    return " ".join(out)


DEV_MESSY = [(messy(q), g, f, s, sp) for q, g, f, s, sp in DEV]
for q, *_ in DEV_MESSY[:3]:
    show("for example", q)
print(HEAD)
messy_rows = {}
for name in ["grounded (043)", "assistant"]:
    messy_rows[name] = evaluate(SYSTEMS[name], DEV_MESSY)
    line(name + ", messy", messy_rows[name])
messy_rows["assistant without spelling"] = evaluate(ABLATIONS["assistant without spelling"], DEV_MESSY)
line("assistant without spelling, messy", messy_rows["assistant without spelling"])

# ---------------------------------------------------------------------------
# 5. Open the sealed test, once
# ---------------------------------------------------------------------------
print("\n5. The sealed test (30 support-inbox questions), opened once")
print(HEAD)
test_rows = {}
for name, s in SYSTEMS.items():
    test_rows[name] = evaluate(s, TEST)
    line(name, test_rows[name])
for other in ["everyone to a person", "grounded (043)"]:
    m, lo, hi, nd = paired(test_rows["assistant"], test_rows[other])
    show(f"test: assistant minus {other}", f"{m:+.0f}  [{lo:+.0f}, {hi:+.0f}]  (differ on {nd} of {len(TEST)})")
A = test_rows["assistant"]
ans, una = [r for r in A if r["answerable"]], [r for r in A if not r["answerable"]]
show("test: answerable answered right", f"{sum(r['out'] == 'right' for r in ans)}/{len(ans)}")
show("test: unanswerable handed over", f"{sum(r['out'] == 'handover' for r in una)}/{len(una)}")


def upper_95(k, n):
    """Exact (Clopper-Pearson) upper 95% bound on a rate, after k events in n."""
    lo, hi = k / n, 1.0
    for _ in range(60):
        p = (lo + hi) / 2
        cdf = sum(comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(k + 1))
        lo, hi = (p, hi) if cdf > 0.025 else (lo, p)
    return hi


k_wrong = sum(r["out"] == "wrong" for r in A)
show("test: wrong answers | exact upper 95% bound on the rate", f"{k_wrong}/{len(A)} | {upper_95(k_wrong, len(A)):.1%}")
print("\n    Every test question the assistant got wrong:")
for r in A:
    if r["out"] == "wrong":
        print(f"    [{r['slice']}] {r['q']}\n        -> {r['a'][:110]}")
if not k_wrong:
    print("    (none)")
print("\n    Test questions it could have answered, and handed over:")
for r in ans:
    if r["out"] == "handover":
        print(f"    [{r['slice']}] {r['q']:<62} {r['trace'][-1]}")

# ---------------------------------------------------------------------------
# 7. Track B starter: the same retrieval over different documents. BM25 only
# (the embedding stand-in only knows bike-share words), over this course's
# own phase 4 lesson READMEs, one chunk per section.
# ---------------------------------------------------------------------------
print("\n7. Track B starter: searching this course's earlier phase 4 lessons")
readmes = sorted(p for p in HERE.parent.glob("lesson-0*/README.md") if p.parent != HERE)   # not this one
if readmes:
    course = []
    for p in readmes:
        for c in structured_chunks(p.read_text()):
            course.append({"title": p.parent.name[:10] + " > " + c["title"], "text": c["text"], "heading": True})
    cdocs = [tokens(c["text"]) for c in course]
    cidf, cavg = idf_table(cdocs), np.mean([len(d) for d in cdocs])

    def course_bm25(q, k1=1.5, b=0.75):
        out = np.zeros(len(cdocs))
        for i, d in enumerate(cdocs):
            for t in set(tokens(q)):
                f = d.count(t)
                if f:
                    out[i] += cidf[t] * f * (k1 + 1) / (f + k1 * (1 - b + b * len(d) / cavg))
        return out

    show("lesson READMEs | section chunks", f"{len(readmes)} | {len(course)}")
    for q in ["What is reciprocal rank fusion?", "Why does the KV cache use so much memory?"]:
        top = ranking(course_bm25(q))[:3]
        print(f"    {q}\n      " + "\n      ".join(course[i]["title"][:80] for i in top))
else:
    print("    (no lesson folders next to this one: run it from the repo to try track B)")

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))
names = list(SYSTEMS)
for ax, rows, title in [(ax1, dev_rows, f"Dev ({len(DEV)} questions)"), (ax2, test_rows, f"Sealed test ({len(TEST)} questions)")]:
    bottom = np.zeros(len(names))
    for o, col in [("right", "tab:green"), ("handover", "tab:gray"), ("wrong", "tab:red")]:
        v = np.array([sum(r["out"] == o for r in rows[nm]) for nm in names])
        ax.bar(names, v, bottom=bottom, color=col, label=o)
        bottom += v
    for j, nm in enumerate(names):
        ax.text(j, bottom[j] + 0.5, f"cost {summary(rows[nm])[1]:.0f}", ha="center", fontsize=8)
    ax.set_ylim(0, bottom.max() * 1.25)
    ax.set_title(title)
    ax.tick_params(axis="x", labelsize=8)
ax1.set_ylabel("questions")
ax1.legend(fontsize=8, loc="upper left", ncol=3)
fig.suptitle("Right, handed over, or wrong (cost per 100 questions above each bar)", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "assistant.png", dpi=120)
print("\nSaved output/assistant.png")
