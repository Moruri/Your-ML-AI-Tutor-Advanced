# Lesson 036 - Exercises

Three quick checks, two hands-on experiments, and an optional puzzle.
Predict first, then run.

Activate your venv. For the hands-on tasks, copy `lesson.py` somewhere
of your own and edit the copy. From the repo root:

```bash
mkdir -p my_work_036
cp lessons/phase-4-llm-internals-agents-and-rag/lesson-036-context-windows-and-long-documents/lesson.py my_work_036/
cd my_work_036
python lesson.py
```

A full run takes a second or two. The useful pieces: `words` is the
document, `FACTS` holds (fact, question, answer) triples,
`visible(spans)` returns the facts wholly inside a list of (start, end)
word spans, `fixed_chunks(size, stride)` and `sentence_chunks(size)`
cut the document, `chunks` is the sentence-aware list used in section
4, `bag(words)` turns text into word counts, `score_chunk(question, s,
e)` scores one chunk, and `pick_first(budget)` and
`pick_matching(question, budget)` fill a budget.

---

## 1. What actually fits?

A model has an 8,192-token window. Your system prompt and instructions
take 600 tokens, you reserve 1,000 tokens for the answer, and the user
uploads a 25,000-token contract.

a) How many tokens of the contract can go in?
b) What share of the contract is that?
c) If the user's question is about a termination clause on page 31 of
   40, and the tool keeps the start of the document, what happens?

<details>
<summary>Check yourself</summary>

a) 8,192 - 600 - 1,000 = **6,592 tokens**.

b) 6,592 / 25,000 = **about 26%**: roughly the first ten pages.

c) **The clause never reaches the model.** It will either say it can't
find one or, worse, answer from general knowledge about contracts.
Nothing in the output tells you the clause was cut, which is why
truncation should be logged and, ideally, replaced by choosing chunks
for the question (section 4).

</details>

---

## 2. Overlap by hand

You chunk a document into 512-token pieces.

a) With a stride of 384, what's the overlap, and how much extra text
   do you store and search?
b) Your longest important unit is a table row of up to 150 tokens.
   What's the largest stride that never splits one?
c) Section 2 found that 16 words of overlap saved every fact. Why
   exactly 16?

<details>
<summary>Check yourself</summary>

a) Overlap 512 - 384 = **128 tokens**. Each stride of 384 new tokens is
read as 512, so the overhead is 512 / 384 - 1 = **33%**, the "stride
96 of 128" row scaled up.

b) Overlap must be at least 150 - 1 = 149, so the stride can be at most
512 - 149 = **363 tokens**.

c) The longest fact is **17 words**, and an overlap of L - 1 = 16 means
any 17-word span starting anywhere fits wholly inside some chunk. With
15 words of overlap, a 17-word fact starting at just the wrong place
would still be cut.

</details>

---

## 3. Diagnose the pipeline

Say what's most likely going on, and what you'd try.

a) A meeting summariser does well on short meetings. On two-hour
   transcripts that fit in its window, it reliably reports the opening
   and the closing decisions and misses the ones made in the middle.
b) A team raises their model's maximum length from 4k to 16k in the
   config. Short prompts still work; long ones produce fluent nonsense
   after a few thousand tokens.
c) A RAG assistant answers "how many bikes have a child seat?" with
   "I couldn't find that", although the handbook says it plainly.
d) A chunker splits a price table so that each chunk has some rows,
   but only the first has the column headers. Answers about prices in
   later chunks are often wrong.

<details>
<summary>Check yourself</summary>

a) **Lost in the middle.** Everything fits, but the middle is used less
reliably. Summarise in pieces and then combine (map-reduce), or ask for
decisions section by section.

b) **Positions past the end of training** (section 3). The slow rotary
pairs are seeing angles they never learned. Use position interpolation
or a scaling method the model supports, and ideally a short fine-tune
at the new length. Changing a number in the config isn't enough.

c) **Lexical retrieval failing on common words** (section 4): "child
seat" appears in many unhelpful chunks, and the fact says "child seats
are fitted on 120 bikes". Better retrieval (embeddings, hybrid search,
reranking: lesson 042), or check whether the right chunk is in the top
20 and only the budget is cutting it.

d) **Chunking ignored the structure.** A row without its header is a
list of numbers. Chunk tables as tables: repeat the header in every
chunk, or turn each row into a self-contained sentence.

</details>

---

## 4. Hands-on: does stemming fix the misses?

The three misses in section 4 had word-form mismatches ("seat" against
"seats", "ride" against "rides"). The classic fix is **stemming**:
reduce words to a common root before matching.

1. Write a crude `stem(w)` that strips a final "s" from words longer
   than three letters (but not from words ending in "ss"). Redefine
   `bag()` to stem every word, then rebuild `df` (clear it and refill
   it from `chunks`, as the script does).
2. Predict, then recompute the rank of the right chunk for every
   question and the number of questions answered within a 1,024-word
   budget.
3. Why didn't it help more? Look at where "child seat", "dock" and
   "harbour station" appear in the document.

<details>
<summary>What you should see</summary>

Hardly any change: still **9 of 12** answered. The ranks for the misses
move around (about 11, 17 and 13 instead of 11, 24 and 9), and one
question that used to rank first slips to fourth. The word forms
weren't really the problem. The filler sentences mention the child
seat, the dock and the harbour station over and over, so those words
are **common** in this document and carry little weight, and stemming
makes "docks" match even more filler. The fact's distinctive content
("120 bikes", "yellow sticker", "64 docks") isn't in the question at
all. That's the gap meaning-based retrieval and rerankers try to close.

</details>

---

## 5. Hands-on: how big a budget do you need?

1. For budgets of 256, 512, 1,024, 2,048 and 4,096 words, count the
   questions answerable with `pick_first` and with `pick_matching`.
   Predict the shape of both curves first.
2. At what budget does truncation catch up with retrieval?
3. What does the matching curve tell you about whether to buy a bigger
   window or a better retriever?

<details>
<summary>What you should see</summary>

```
  budget   first   matching
     256       1          9
     512       1          9
    1024       2          9
    2048       3         11
    4096       6         12
```

Truncation grows roughly in proportion to the budget: half the document
gives about half the facts. Retrieval answers 9 with just **256 words**
(two chunks), because for most questions the right chunk ranks first;
it's flat until 2,048, then reaches all 12 at 4,096, more than half the
document. So with a good ranking, a small window does almost all the
work; the last few questions are bought with a lot of extra text.
Truncation never catches up within the range, because it doesn't look
at the question. Improving the ranking for the hard three would be far
cheaper than an eight times bigger window.

</details>

---

## 6. Optional puzzle: stretch only what needs stretching

Position interpolation multiplied **every** position by 0.25. Section 3
showed that the 18 fast pairs had already seen every angle in training,
and only the 14 slow pairs were out of range.

a) What would happen if you scaled only the slow pairs and left the
   fast ones alone?
b) What does that buy you compared with plain interpolation?
c) Why might the pairs near the boundary (wrapped just once or twice in
   training) need a compromise?

<details>
<summary>One answer</summary>

a) The slow pairs come back into the range they were trained on, so
nothing is out of distribution, while the fast pairs keep their full
**one radian per token**: neighbouring words stay as distinguishable as
they were in training.

b) **Reach without losing resolution.** Plain interpolation cut the
score change between neighbouring gaps from 1.57 to 0.40; leaving the
fast pairs alone keeps local detail, which is what most of language
depends on (the next word, the word before).

c) A pair that wrapped once has seen every angle, but only at one
spacing; scaling it a little preserves more of what it learned than
scaling it fully or not at all. Methods like NTK-aware scaling and YaRN
are, at heart, careful answers to this: a smooth schedule of how much
to stretch each pair, from "not at all" for the fastest to "fully" for
the slowest.

</details>
