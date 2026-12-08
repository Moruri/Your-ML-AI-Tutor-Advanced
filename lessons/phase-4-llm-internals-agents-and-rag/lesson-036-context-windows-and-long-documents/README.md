# Lesson 036 - Context, windows and long documents

**Phase 4 - LLM internals, fine-tuning, agents and advanced RAG** | Week 4, Day 2 | Tuesday 2026-12-08

> **Goal:** Chunk, stride and position a long document, and see what
> falls out of a finite window.

Time: about 75 minutes to read and run, plus the exercises. Needs only
`numpy` and `matplotlib`, downloads nothing, and the script takes a
second or two on a laptop CPU.

---

Lesson 035 ended with a sliding window that saved memory by forgetting.
Today the window isn't a trick, it's the wall. Every model has a
**context window**, a maximum number of tokens it can read at once, set
by how it was trained and by the memory sums from yesterday. Documents
don't care. Contracts, manuals, meeting transcripts and codebases are
routinely longer than any window you can afford, and even when they
fit, paying for all of them on every question is wasteful.

So something has to decide what the model gets to see. It might be a
truncation rule nobody thought about, a chunker in a RAG pipeline, or
a setting that stretches the model's positions past what it was
trained on. Each one quietly decides which facts exist as far as the
model is concerned. Today we make those decisions visible, on a
document where we know exactly where every fact is.

## How to follow along

Venv active, `python` in the repo root:

```bash
python lessons/phase-4-llm-internals-agents-and-rag/lesson-036-context-windows-and-long-documents/lesson.py
```

It saves `output/context.png`: what three truncation rules keep, how
often chunk seams cut sentences, and what rotary angles do past the
training length. Everything is seeded, so your numbers should match
these. Words stand in for tokens throughout (lesson 033 showed a token
is often a bit less than a word), which keeps the arithmetic readable.

## 1. The document and the window

The script writes a **rider handbook** for our bike-share service: 520
sentences of the kind of text real handbooks are full of ("staff at the
museum station can help with questions about the monthly pass"), with
**twelve facts** placed evenly from start to end. Each fact has a
question with one right answer: the weekend-pass deposit is 350
shillings, a cargo bike carries up to 80 kilograms, the harbour station
has 64 docks, and so on. A fact counts as **visible** only if its whole
sentence is inside what the model reads.

The window is 1,024 words. Three common ways to make the document fit:

```
  document length                                        -> 7,584 words, 520 sentences, 12 facts
  window                                                 -> 1,024 words (14% of the document)
  fact positions (word offsets)                          -> 124 780 1447 2114 2790 3450 4102 4766 5440 6091 6777 7458
    keep the start (cut the end)           sees  2/12 facts: [0, 1]
    keep the end (cut the start)           sees  2/12 facts: [10, 11]
    keep start and end (cut the middle)    sees  2/12 facts: [0, 11]
```

Obvious once you see it, and easy to forget in practice: **truncation
keeps whatever happens to be where you cut**, and the rule only decides
which two facts survive. "Keep the end" is what a chat app does when a
conversation grows too long (the oldest turns go first), so that's
where instructions at the start of a chat disappear. "Keep the start"
is what many tools do by default with a long upload, so the conclusion
of the report is gone. Neither looked at the question.

Even when everything fits, position still matters. Studies of real
long-context models (the best known is titled *Lost in the Middle*)
found that facts near the middle of a long prompt are used less
reliably than facts near the start or end. A finite window is the hard
version of that problem; the middle is the soft version.

## 2. Chunking and stride

If the document won't fit, cut it into **chunks** that will, and decide
later which chunks to read (section 4). The simplest chunker takes
fixed-size pieces; a **stride** smaller than the chunk size makes them
overlap.

```
    chunking                           chunks  words read  overhead  facts split
    fixed 128, no overlap                  60       7,584        0%            3
    fixed 128, stride 112 (overlap 16)     68       8,656       14%            0
    fixed 128, stride 96 (overlap 32)      79      10,080       33%            0
    fixed 128, stride 64 (overlap 64)     118      15,072       99%            0
    sentences, up to 128                   63       7,584        0%            0
  fact sentence length (words), min / max                -> 13 / 17
```

With no overlap, **three of the twelve facts are cut in half** by a
seam: the first half of "the deposit for a weekend pass is ..." in one
chunk and "... 350 shillings" in the next. No retriever can fix that
afterwards; neither chunk contains the answer.

Overlap fixes it, and the rule is simple: **a fact of L words is never
split if the overlap is at least L - 1**. Our facts are at most 17
words, so 16 words of overlap saves all of them, for 14% more text to
store and search. Bigger overlaps buy nothing more here and cost up to
twice the reading. The last row is usually the better answer: **cut at
sentence boundaries**, packing whole sentences until the next one
wouldn't fit. No sentence is split and nothing is read twice. (Real
documents add paragraphs, headings and tables; the principle is the
same: cut where the text has seams, not where the counter does.)

How often does a seam hit? Twelve facts is a small sample, so the
script asks it of every sentence in the document:

```
  sentences cut by a seam, chunk size 32/64/128/256/512  -> 43% 22% 11% 5% 2%
  rough expectation (mean length 14.6 - 1) / chunk size  -> 42% 21% 11% 5% 3%
```

A sentence of L words is cut whenever a boundary lands inside it, which
happens with probability about (L - 1) / chunk size. Small chunks are
attractive for retrieval (each one is about one thing), but at 32 words
nearly half of all sentences are broken. Bigger chunks split less but
fill the window faster with text that isn't about the question.

## 3. Positions past the end of training

Sometimes the answer is "use a bigger window". That runs into the
memory bill from lesson 035, and into a quieter problem: **the model
only learned positions it saw in training**.

Most current models use **rotary position embeddings** (RoPE). Instead
of adding a position vector (lesson 022), RoPE rotates each pair of
dimensions of the query and key by an angle proportional to the
position, with each pair rotating at its own speed, from one radian per
token down to a tiny fraction. The payoff is that the attention score
depends only on the **gap** between query and key:

```
  score q at 10, k at 3  /  q at 1010, k at 1003         -> -2.613774 / -2.613774 (only the gap of 7 matters)
```

Now suppose the model was trained on gaps up to 1,024 and you feed it
4,096 (head size 64, so 32 rotating pairs):

```
  dimension pairs (of 32) fully wrapped within 1024 tokens -> 18
  pairs pushed to angles never seen, at offset 4096      -> 14
  slowest pair: arc seen in training / needed at 4096    -> 0.137 / 0.546 rad
```

The 18 fast pairs went all the way round the circle during training,
so every angle is familiar. The 14 slow pairs never did: the slowest
only ever turned through 0.137 radians, and at a gap of 4,096 it's
asked to turn 0.546, four times further than anything it was trained
on. Those slow pairs are exactly the ones that tell the model "this is
far away", and now they're showing it values it has never learned to
read. That's why simply raising the maximum length usually produces
garbage beyond the trained range.

**Position interpolation** squeezes the new range into the old one:
multiply every position by 1,024 / 4,096 = 0.25 before rotating.

```
  with position interpolation (scale 0.25): pairs unseen -> 0
  fastest pair: angle between neighbours, before / after -> 1.00 / 0.25 rad
  score change, gap d -> d+1 (d = 1..8), original positions -> 1.57
  score change, gap d -> d+1 (d = 1..8), interpolated positions -> 0.40
```

No angle is out of range any more. The price is **resolution**:
neighbouring tokens are now a quarter as far apart in angle, so moving
a key one step changes the attention score by 0.40 on average instead
of 1.57. The model has to tell "next word" from "two words back" with a
quarter of the signal. In practice, interpolation is followed by a
short fine-tune at the longer length so the model adjusts, and later
methods (you'll see names like NTK-aware scaling and YaRN) stretch the
slow pairs more than the fast ones, which keeps local resolution while
fixing reach. The right panel of the figure shows the slowest pair's
curve continuing past the training length, and the interpolated one
staying inside it.

## 4. Choosing what goes in

Back to the handbook. Sentence-aware chunks, a 1,024-word budget for
document text, and a question. Two ways to fill the budget:

- **the first chunks that fit**, which is truncation again;
- **the chunks that match the question**, ranked by a simple score:
  shared words, with rare words counting more (an idf weight, the
  oldest trick in search engines). A tiny retriever.

```
  chunks in the document / budget                        -> 63 chunks / 1024 words
  questions whose fact is in the window: first chunks that fit -> 2/12
  questions whose fact is in the window: chunks that match the question -> 9/12
  rank of the right chunk, per question                  -> 1 1 1 1 1 1 2 1 11 24 9 1
  questions where it ranked first                        -> 8/12
```

Same budget, same model, **2 answerable questions become 9**, because
the budget is spent on text that's about the question. This is the core
of retrieval-augmented generation, and it's why RAG exists at all: not
because models can't read, but because windows are finite and most of
a document is irrelevant to any one question.

The three misses are worth reading:

```
    missed (rank 11): how long can each ride on a day ticket be ?
        fact says: a day ticket includes unlimited rides of up to 45 minutes each .
    missed (rank 24): how many bikes have a child seat ?
        fact says: child seats are fitted on 120 bikes , marked with a yellow sticker on the frame .
    missed (rank 9): how many docks does the harbour station have ?
        fact says: the harbour station has 64 docks , the largest in the network .
```

The words in these questions ("day ticket", "child seat", "harbour
station", "dock") appear **all over the handbook**, in filler sentences
that say nothing useful, while the fact itself phrases things
differently ("rides" not "ride", "seats" not "seat", "has" not
"have"). Word overlap ranks the distractors higher. Exercise 4 tries
the obvious fix and finds it isn't enough; lesson 042 brings in
embeddings, hybrid search and reranking for exactly these cases.

The alternative to choosing is reading everything:

```
  read every chunk separately (map step): words read     -> 7,584 per question, 63 model calls
  attention pairs: whole document at once / chunk by chunk -> 57.5 M / 0.92 M
```

**Map-reduce** runs the question over every chunk separately and then
combines the partial answers. It never misses for lack of a good score,
but it costs 63 model calls per question, and facts that only make
sense together (a rule in chunk 5 and its exception in chunk 40) get
read in separate calls. The last line is lesson 021's quadratic again:
attending over the whole document at once compares 57.5 million pairs,
chunk by chunk only 0.92 million, which is the other reason long
windows are expensive even when you can afford the memory.

## What to remember

- A context window is a **hard limit**, and whatever decides what goes
  in also decides which facts exist. **Truncation** keeps whatever sits
  where you cut; it never looks at the question.
- Even inside the window, the **middle** of a long prompt tends to be
  used less reliably than the start and end.
- **Chunk seams cut facts** with probability about (length - 1) /
  chunk size. Overlap of at least (fact length - 1) prevents it at a
  cost in duplicated text; **cutting at natural boundaries** (sentences,
  paragraphs, headings) usually prevents it for free.
- **RoPE** makes scores depend on the gap between tokens, but slow
  dimension pairs never see large gaps in training. **Position
  interpolation** brings them back into range at the cost of local
  resolution, usually repaired by a short fine-tune.
- **Choosing chunks by the question** beats truncation by a wide margin
  for the same budget. Lexical scoring fails when the question's words
  are common and the fact's words are different. **Reading everything**
  (map-reduce) is thorough but costs a model call per chunk.

## What to do now

1. Run `lesson.py` and look at `output/context.png`.
2. Do the exercises in [`exercises.md`](exercises.md).
3. Next: lesson 037, **Fine-tuning versus prompting, honestly**. We've
   been looking inside models; next we start changing them, and the
   first question is whether you need to at all.
