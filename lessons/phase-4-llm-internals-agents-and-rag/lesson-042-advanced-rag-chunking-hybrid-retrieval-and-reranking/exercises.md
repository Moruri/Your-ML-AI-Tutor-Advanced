# Lesson 042 - Exercises

Three quick checks, two hands-on experiments, and an optional puzzle.
Predict first, then run.

Activate your venv. For the hands-on tasks, copy the lesson folder's
`lesson.py` **and** `handbook.md` somewhere of your own and edit the
copy. From the repo root:

```bash
mkdir -p my_work_042
cp lessons/phase-4-llm-internals-agents-and-rag/lesson-042-advanced-rag-chunking-hybrid-retrieval-and-reranking/{lesson.py,handbook.md} my_work_042/
cd my_work_042
python lesson.py
```

A full run takes about a second. The useful pieces: `FIXED` and
`STRUCT` are the two chunk lists (each chunk a dict with `title` and
`text`); `BM25(chunks)` and `Dense(chunks)` each have `.scores(query)`;
`hybrid_scores(query, [bm25, dense])` fuses them; `Reranker(chunks)`
has `.score(query, i)` and `.rerank(query, ids)`; `pipeline(chunks,
method, k, rerank, pool)` returns a `retrieve(query)` function;
`generate(query, chunks, ids)` is the extractive generator; `QUESTIONS`
pairs each question with its gold answer.

---

## 1. Fuse it by hand

Reciprocal rank fusion gives each chunk 1 / (K + rank) from each
retriever, with K = 60.

a) Check section 3's table: what's the RRF score of a chunk ranked 3rd
   by BM25 and 2nd by the embedding?
b) Chunk A is 1st for BM25 and 10th for the embedding. Chunk B is 4th
   for both. Which wins with K = 60? With K = 0?
c) What is K for, then?

<details>
<summary>Check yourself</summary>

a) 1/63 + 1/62 = 0.01587 + 0.01613 = **0.03200**, matching E-17 (and
E-23, whose ranks are the same two numbers the other way round, so
they tie exactly).

b) K = 60: A gets 1/61 + 1/70 = 0.03068, B gets 2/64 = 0.03125, so **B
wins**, narrowly. K = 0: A gets 1/1 + 1/10 = 1.1, B gets 2/4 = 0.5, so
**A wins** by a mile.

c) K sets how much **first place** is worth compared with being
consistently good. With K = 0, rank 1 is worth twice rank 2 and ten
times rank 10, so one retriever's favourite dominates. With K = 60 the
curve is flat near the top, and a chunk both retrievers like beats one
that only one of them loves. 60 came from experiments on standard
retrieval benchmarks and is a good default, but it is a knob.

</details>

---

## 2. Which retriever wins?

For each query against a big real handbook, say whether BM25 or
embeddings would do better, and why.

a) "What is plan PX-200?"
b) "My bike got wrecked on the road, who do I tell?"
c) "refnd for duble charge" (typos)
d) "How long do I have to report damage on an annual plan?", with
   fixed 40-word chunks.

<details>
<summary>Check yourself</summary>

a) **BM25.** A product code is a rare exact token, which is what IDF
rewards most. An embedding will happily return PX-100 and PX-300 as
"similar".

b) **Embeddings.** The handbook says "damaged" and "report", the user
says "wrecked" and "tell". BM25 shares only "bike", a word in every
section.

c) **Neither, here.** BM25 needs the exact token, and our stand-in
embedding has never seen "refnd". Real embedding models split words
into sub-word pieces (lesson 033) and often cope with small typos;
otherwise a spelling-correction step or character n-gram search helps.
This is one reason hybrid isn't the end of the road.

d) **Neither: it's a chunking problem.** The chunk with the answer
doesn't contain "annual" (section 1). No retriever can find words that
aren't in the chunk. Fix the chunks.

</details>

---

## 3. Diagnose it

Say what's most likely going on, and what you'd check or change.

a) Your RAG bot answers questions about the 2025 refund policy with the
   2024 one. Both documents are in the index.
b) Recall@3 is 95% on your evaluation set, but users say answers are
   often wrong.
c) Questions about error codes are answered with the wrong code's fix.
   Everything else is fine. You use embedding search only.
d) After switching from 200-word to 1,000-word chunks, recall@3 went
   up and answer accuracy went down.

<details>
<summary>Check yourself</summary>

a) **Right topic, wrong instance**, the annual-versus-monthly failure
at document scale. The two policies are nearly identical to an
embedding. Put the version and date in each chunk's heading path, store
them as metadata and **filter** before ranking (only current
documents), or remove superseded documents from the index.

b) Retrieval is fine, so look at **generation**: is the model using the
retrieved text, or answering from its own memory? Is the answer
somewhere in the top 3 but not used, as with E-17 in section 5? Measure
faithfulness separately (lesson 043).

c) **Identifiers are the embedding's blind spot** (section 2: cosine
0.95 between E-71 and E-17). Add BM25 and fuse with RRF. Checking each
answer contains the same code as the question is a cheap extra guard.

d) Bigger chunks contain the answer more often (recall up), but each
one carries more unrelated text, so the generator has more to pick the
wrong sentence from, and the context window fills faster (lesson 036).
Chunk size is a trade-off; measure both numbers whenever you change it.

</details>

---

## 4. Hands-on: window size and overlap

1. Change `WINDOW = 40` to 25, then 60, then 100. For each, predict
   and then note the number of fixed chunks, how many gold answers are
   cut in two, and the first two rows of section 5.
2. Back at 40, give the fixed chunks **50% overlap**: in `fixed_chunks`,
   step by `size // 2` instead of `size`. Predict, then run.

<details>
<summary>What you should see</summary>

```
WINDOW = 25   19 chunks, 1 answer cut ('15 cm')          naive 4/12 recall@1, 8/12 recall@3, 3/12 answers
WINDOW = 60    8 chunks, 2 cut ('push the bike fully',
                         '15 cm')                         naive 7/12 recall@1, 10/12 recall@3, 6/12 answers
WINDOW = 100   5 chunks, 1 cut ('15 cm')                  naive 6/12 recall@1, 11/12 recall@3, 4/12 answers
40, overlap   24 chunks, 0 cut                            naive 8/12 recall@1, 11/12 recall@3, 7/12 answers
```

There's no good window size. Every size cuts something different, and
there's no monotone trend: 60 beats both 25 and 100 here, by luck of
where the boundaries fall. At 100 words almost every chunk mixes
sections, so recall@3 is high (the answer is *somewhere* in the top
3) but the generator is surrounded by the wrong plan's rules.

Overlap helps a lot: nothing is cut in two any more, and naive answers
go from 4 to 7. It's still well short of structured chunks (10, then 11
with reranking), because overlap fixes **boundaries** but not
**context**: the 72-hour sentence is still in chunks that don't say
"annual". Use overlap *inside* long sections, together with headings,
not instead of them.

</details>

---

## 5. Hands-on: fix the E-17 answer

The advanced pipeline retrieved the right chunk for "The dock shows
E-17. What should I do?" and still answered with the sentence that names
the code. Make `generate` consider pairs of neighbouring sentences: in
its loop, replace each sentence by itself joined to the next one
(`" ".join(sents[j:j + 2])`).

Predict which rows of section 5 change, then run.

<details>
<summary>What you should see</summary>

```
    naive: fixed chunks, embedding             5/12     8/12  0.56     5/12
    fixed chunks, hybrid                       5/12     8/12  0.57     7/12
    structured, embedding                     11/12    12/12  0.96    11/12
    structured, BM25                          11/12    11/12  0.93    11/12
    structured, hybrid                        11/12    12/12  0.94    11/12
    advanced: structured, hybrid, rerank      12/12    12/12  1.00    12/12
```

The retrieval columns don't move at all (you changed nothing upstream),
and every answers column goes up by one or two. The advanced pipeline
reaches 12 of 12. A two-sentence answer contains "Push the bike fully
into the dock", which is what the person needed.

Two lessons in one. First, the **answer** number mixes retrieval and
generation; only by keeping recall@k beside it could you see that this
change was purely on the generation side. Second, the generator matters
even when retrieval is perfect. A real model reads the whole chunk and
would likely get E-17 right, but it brings its own failures: ignoring
the context, or blending two chunks into an answer neither one says.
That's what faithfulness measures, next lesson.

</details>

---

## 6. Optional puzzle: why not rerank everything?

On this handbook, running the reranker over **all ten** chunks, with no
first stage, also gets recall@1 of 12/12. So why bother with BM25,
embeddings and fusion at all?

<details>
<summary>One answer</summary>

Because ten chunks is not a real index. A cross-encoder reranker runs a
transformer on **every (question, chunk) pair**, at query time, with
nothing precomputed. At, say, 10 ms per pair, reranking 50 candidates
takes half a second; reranking a million chunks takes nearly three
hours, per question. The first stage exists to make the expensive
reader's job small: chunk vectors and BM25 statistics are computed once
in advance, and a lookup over millions of chunks takes milliseconds.

There's a quality reason too. A reranker sees only what it's shown, so
**the first stage sets the ceiling**: a chunk outside the pool can't be
reranked to first. That's why the pool is generous (we use 8 for a top
3) and why hybrid matters: it's the cheapest way to make sure the right
chunk is somewhere in the pool. Measure recall at the pool size (say
recall@20 or @50) for the first stage, and recall@1 or @3 after
reranking. They answer different questions.

</details>
