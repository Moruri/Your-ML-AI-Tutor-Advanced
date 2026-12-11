# Lesson 042 - Advanced RAG: chunking, hybrid retrieval and reranking

**Phase 4 - LLM internals, fine-tuning, agents and advanced RAG** | Week 4, Day 5 | Friday 2026-12-11

> **Goal:** Combine lexical and embedding search, rerank the hits, and
> show a case where naive RAG fails.

Time: about 75 minutes to read and run, plus the exercises. Needs only
the standard library, `numpy` and `matplotlib`, downloads nothing, and
the script runs in about a second on a laptop CPU.

---

Lessons 040 and 041 gave a model tools so it could fetch facts it
didn't know. Most facts people want an assistant to know aren't behind
a neat function, though. They're in documents: a handbook, a policy, a
wiki nobody has tidied since 2023. **Retrieval-augmented generation**
(RAG) is the document version of a tool call: before the model answers,
find the few passages most likely to hold the answer and put them in
front of it.

The simple version takes an afternoon: cut the documents into equal
pieces, turn each into an embedding, and for each question take the
nearest few. It demos beautifully. Then someone asks about the *annual*
plan and gets the monthly plan's answer, stated with total confidence,
and nobody can say why. Today we build the simple version and the
careful one side by side on a small handbook, one piece at a time, and
look at exactly where the simple one goes wrong.

## How to follow along

Venv active, `python` in the repo root:

```bash
python lessons/phase-4-llm-internals-agents-and-rag/lesson-042-advanced-rag-chunking-hybrid-retrieval-and-reranking/lesson.py
```

It reads [`handbook.md`](handbook.md) from the lesson folder, a short
rider handbook for a made-up bike-share service (every figure in it is
invented), and saves `output/rag.png`. Everything is deterministic, so
your numbers should match these. Read the handbook first; it takes two
minutes and you'll want to know what's in it.

**Two stand-ins, stated up front.** No model is downloaded. The
**embedding** is a small hand-built one: words that mean similar things
("refund", "reverse", "money") share most of their vector, the way a
trained embedding model learns from billions of sentences; words it
"never saw in training", like the code `E-71`, get a weak, arbitrary
vector. The **generator** is extractive: it returns the sentence from
the retrieved chunks that best matches the question. A real model
writes better prose, but it can only use what retrieval hands it, and
retrieval is today's subject.

## 1. Chunking

Retrieval doesn't return documents; it returns **chunks**, and the
chunk is all the model sees. So how you cut matters before anything
else does.

```
  words in the handbook                                  -> 484
  fixed chunks (40 words each)                           -> 12
  structured chunks (one per section)                    -> 10
  gold answers cut in two by the fixed windows           -> 2: ['push the bike fully', 'kes 5 per minute']
  fixed chunk holding '72 hours'                         -> riding it, report the damage in the app within 72 hours. Cancellations in the first 30 days get a pro-rated refund; afte ...
  structured chunk holding '72 hours'                    -> Plans > Annual plan. The annual plan costs KES 14,000 for twelve months, paid upfront. Rides of up to 60 minutes each ar ...
```

**Fixed chunks** strip the formatting and cut every 40 words, wherever
that falls. Two of our twelve gold answers are cut clean in half, so no
chunk contains them at all. Worse is the third line: the chunk holding
"within 72 hours" starts mid-sentence, and the words "annual plan" are
in the *previous* chunk. Read on its own, that chunk is about some plan,
nobody knows which.

**Structured chunks** follow the document's own sections (the smallest
heading level) and write the **heading path** at the top of each chunk:
"Plans > Annual plan." Now the 72-hour rule travels with the words that
say which plan it belongs to. Two lines of code, and it's the biggest
win in the lesson, as you'll see in section 5.

Real documents are messier (sections run to pages, tables, PDFs with no
headings at all), and the usual answer is a mix: split on structure,
then split long sections into windows that **overlap**, and always
carry the heading. Exercise 4 tries overlap.

## 2. Two retrievers

**BM25** is the workhorse of keyword search. It scores a chunk by the
query words it contains, with three refinements: rare words count for
more (the IDF term, so "E-71" outweighs "dock"), the tenth repeat of a
word adds little (saturation, `k1`), and long chunks don't win just by
being long (length normalisation, `b`). It's a dozen lines in
`class BM25`.

**Embedding search** turns the question and each chunk into a vector
and ranks chunks by cosine similarity. It matches *meaning*, not
spelling.

Each one is good at what the other is bad at:

```
    What does E-71 on the dock screen mean?
      BM25       Dock screen codes > E-71 (5.52) | Dock screen codes > E-23 (2.52) | Dock screen codes > E-17 (2.34)
      embedding  Dock screen codes > E-71 (0.75) | Dock screen codes > E-17 (0.74) | Dock screen codes > E-23 (0.69)
    Can kids use Mji Bikes?
      BM25       Plans > Pay as you go (0.00) | Plans > Monthly plan (0.00) | Plans > Annual plan (0.00)
      embedding  Riding an e-bike (0.35) | Who can ride (0.34) | Lost property (0.20)
  cosine(annual plan, monthly plan)                      -> 0.73
  cosine(E-71, E-17)                                     -> 0.95
  cosine(money back, refund)                             -> 0.92
```

On the **error code**, BM25 is sure (5.52 against 2.52), because the
exact token "e-71" appears in one chunk only. The embedding gets it
right by a hair, 0.75 against 0.74: to it, "code E-71" and "code E-17"
are 0.95 similar. Embedding models really are vague about identifiers,
part numbers, names and numbers, and a hair is not a margin you want
under a support bot.

On **kids**, BM25 has nothing at all: every score is zero, because the
handbook never says "kids". It says "at least 16 years old". The
embedding knows those are related and puts the right chunk second,
just behind the e-bike section, which won on the word "bikes". Notice
also `cosine(annual plan, monthly plan) = 0.73`: to an embedding, the
two plans are close relatives, which matters for any question where
the plan is the whole point.

## 3. Hybrid retrieval: reciprocal rank fusion

The obvious move is to use both. The obvious *way*, adding the scores,
doesn't work: BM25 scores run from 0 to about 6 here and depend on the
query, cosine runs from -1 to 1, and there's no exchange rate between
them. **Reciprocal rank fusion** (RRF) sidesteps the problem by using
only ranks. Each retriever gives every chunk 1 / (K + rank), and we add
them up. K = 60 is the conventional value; it keeps one retriever's
first place from swamping everything else.

```
    chunk                        BM25 rank emb. rank  RRF score
    Dock screen codes > E-71             1         1    0.03279
    Dock screen codes > E-17             3         2    0.03200
    Dock screen codes > E-23             2         3    0.03200
    Riding an e-bike                     5         4    0.03101
```

E-71 is first in both lists and first in the fusion, now by a clear
step rather than by the embedding's hair. The general rule is the
useful one: a chunk near the top of **either** list ends up near the
top of the fused one. You lose little when one retriever is confused
and gain a lot when the other one isn't. Hybrid search is the default
in most production RAG for this reason.

## 4. Reranking

Both retrievers make their vectors or word counts for the question and
for each chunk **separately**, then compare. That's what makes them
fast: chunk vectors are computed once, ahead of time, for millions of
chunks. It's also what limits them.

A **reranker** reads the question and one candidate **together** and
scores how well that candidate answers that question. Real rerankers
are cross-encoder models, a transformer that takes the pair as one
input (lesson 021's attention, across both texts at once). They're
markedly more accurate and far too slow to run on every chunk, so the
pattern is always the same: retrieve a generous pool cheaply, rerank
the pool carefully, keep the top few.

Our stand-in does the same kind of joint reading by hand: each query
word must be matched in the chunk, exactly (full credit, weighted by
rarity) or by a word of the same meaning (part credit, weighted by how
rare *that meaning* is in the handbook); heading words count extra, and
query word pairs that appear side by side earn a bonus. On the E-71
question:

```
  Dock screen codes > E-71                               -> 7.37
  Dock screen codes > E-17                               -> 4.38
  Dock screen codes > E-23                               -> 4.38
  Riding an e-bike                                       -> 1.94
```

Its real value shows on "kids". Both first-stage retrievers ranked the
e-bike section above "Who can ride", because "bikes" is a word the
question and that chunk share. The reranker asks a better question:
which chunk covers *what's rare and specific in the query*? "Bikes"
appears all over a bike-share handbook, so it earns little; the
age-and-guardian meaning appears in one section only, so it earns a
lot, and "Who can ride" moves to first.

## 5. The whole pipeline, naive against advanced

Twelve questions, each with a short gold answer that the right passage
contains. **Recall@k**: is a chunk containing the answer in the top k?
**MRR** (mean reciprocal rank): 1 if the right chunk is first, 1/2 if
second, and so on, averaged. **Answers**: does the generated sentence
contain the gold answer? The generator reads the top 3 chunks.

```
    pipeline                               recall@1 recall@3   MRR  answers
    naive: fixed chunks, embedding             5/12     8/12  0.56     4/12
    fixed chunks, hybrid                       5/12     8/12  0.57     5/12
    structured, embedding                     11/12    12/12  0.96    10/12
    structured, BM25                          11/12    11/12  0.93    10/12
    structured, hybrid                        11/12    12/12  0.94    10/12
    advanced: structured, hybrid, rerank      12/12    12/12  1.00    11/12
```

![recall@1, recall@3 and answer accuracy for six pipelines](output/rag.png)

Read it top to bottom.

- **Naive RAG answers 4 of 12.** Not because embeddings are bad, but
  because it's searching chunks that don't hold the answer, or hold it
  without the words that say what it's about.
- **A better retriever can't fix bad chunks.** Hybrid on fixed chunks
  moves almost nothing. If you take one thing from today: look at your
  chunks before you tune your retriever.
- **Structure-aware chunking is the big jump**, 4 to 10, with the same
  embedding.
- On structured chunks, each retriever alone misses something (BM25
  never finds "kids"; the embedding puts it second), and **hybrid keeps
  the best recall of both**. On ten chunks the differences are small; on
  ten thousand chunks with near-duplicate sections, they're the whole
  game.
- **Reranking** puts the right chunk first every time: recall@1 and MRR
  reach their ceiling.

The case naive RAG gets wrong that matters most:

```
    Q: How long do I have to report damage on an annual plan?
       naive    : If a bike is damaged while you are riding it, report the damage in the app within 24 hours.
       advanced : If a bike is damaged while you are riding it, report the damage in the app within 72 hours.  [right]
```

Trace it. The fixed chunk holding the 72-hour rule doesn't contain
"annual" (section 1), so it never makes the top 3. What does: the chunk
with "Annual plan" and the price (its heading is there, its damage rule
isn't), and the chunk with the **monthly** plan's damage sentence, whose
heading is in yet another chunk. The generator gets a damage sentence
with no plan attached and answers 24 hours. Every step did its job; the
answer is wrong, fluent and confident, and it's wrong in a way that
costs a rider money. That's the signature naive-RAG failure: **right
topic, wrong instance**, caused by context lost at chunking time.

The other naive failures are the same family. The billing sentence
was cut across two windows, and the generator picked the half that
*names* the problem ("charged in error, for example twice") over the
half that fixes it ("open Help, then Billing"). E-71 came back as E-17,
the code next door. "Kids" got the handbook's title paragraph.

And one the advanced pipeline still gets wrong:

```
    Q: The dock shows E-17. What should I do?
       retrieved first : Dock screen codes > E-17  (gold answer is in it: yes)
       answer          : E-17 means the lock is jammed.
```

Retrieval was perfect: right chunk, ranked first. The generator picked
the sentence that *names* the code instead of the one that says *what
to do*. That's a generation failure, and no amount of retrieval work
would fix it. It's why the next lesson measures retrieval and
generation **separately**: if you only score final answers, you can't
tell which half to fix. (Exercise 5 fixes this one.)

## What to remember

- RAG quality starts at **chunking**. Equal windows cut answers in half
  and separate facts from the headings that say what they're about.
  Split on structure, carry the heading path into every chunk, and
  overlap long sections.
- **BM25** nails exact tokens (codes, names, numbers) and is helpless
  with paraphrase. **Embeddings** handle paraphrase and blur
  identifiers and near-siblings ("annual" versus "monthly").
- **Hybrid** retrieval with **reciprocal rank fusion** combines rankings,
  not scores, and keeps the strengths of both.
- A **reranker** reads query and chunk together: slower, sharper. Use it
  on a generous candidate pool, then keep the top few.
- The naive-RAG signature is **right topic, wrong instance**: a fluent
  answer from a neighbouring section. Measure retrieval (recall@k, MRR)
  and answers separately, so you know which half failed.

## What to do now

1. Run `lesson.py`, look at `output/rag.png`, and print the fixed chunks
   and the structured chunks side by side (`FIXED`, `STRUCT`) to see the
   difference with your own eyes.
2. Do the exercises in [`exercises.md`](exercises.md).
3. Next: lesson 043, **Evaluating retrieval and grounded generation**.
   Today's twelve questions were a start. Next we build a proper small
   evaluation set and measure recall, faithfulness and answer quality
   separately, so a change that helps one and hurts another can't hide.
