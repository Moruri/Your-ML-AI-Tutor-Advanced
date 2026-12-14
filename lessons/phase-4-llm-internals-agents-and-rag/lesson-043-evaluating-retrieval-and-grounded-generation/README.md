# Lesson 043 - Evaluating retrieval and grounded generation

**Phase 4 - LLM internals, fine-tuning, agents and advanced RAG** | Week 4, Day 6 | Monday 2026-12-14

> **Goal:** Build a small eval set and measure recall, faithfulness and
> answer quality separately.

Time: about 75 minutes to read and run, plus the exercises. Needs only
the standard library, `numpy` and `matplotlib`, downloads nothing, and
the script runs in about a second on a laptop CPU.

---

Lesson 042 ended on a good number: the advanced pipeline answered 11 of
12 questions. It's worth asking where those twelve came from. They were
written while the pipeline was being built, by the person building it,
and every time something failed it got fixed until it didn't. That's
not cheating; it's how you build anything. But it means the 11 out of
12 tells you how well the pipeline fits the questions it was fitted to,
and nothing about the question a rider types tomorrow.

And "answered" was one number for two jobs. When an answer is wrong,
either retrieval handed the generator the wrong passage, or the
generator fumbled the right one. Those have completely different fixes,
and a single score can't tell you which you need. Today we build a
small evaluation set properly and measure each job **on its own**:
retrieval, then generation, then the two together, with a column that
says whose fault each mistake was.

## How to follow along

Venv active, `python` in the repo root:

```bash
python lessons/phase-4-llm-internals-agents-and-rag/lesson-043-evaluating-retrieval-and-grounded-generation/lesson.py
```

It reads the rider handbook from lesson 042's folder (the made-up Mji
Bikes service; [read it here](../lesson-042-advanced-rag-chunking-hybrid-retrieval-and-reranking/handbook.md)
if you haven't) and saves `output/eval.png`. Everything is
deterministic, so your numbers should match these.

The retrievers are lesson 042's, compressed into one block at the top:
structured chunks, BM25, the embedding stand-in, reciprocal rank fusion
and the reranker. What's new is the evaluation, and **three generator
stand-ins** to evaluate:

- **extractive (042):** lesson 042's generator. It returns the single
  best-matching sentence from the retrieved chunks. It can't invent
  anything, but it can pick the wrong sentence, and it always answers.
- **grounded:** returns the best sentence plus the one after it (the
  fix from lesson 042's exercise 5), and **abstains** ("The handbook
  doesn't say. I'll pass you to a person.") when the context doesn't
  cover the question. More on how in section 4.
- **memory-prone:** behaves like a real language model with a stale
  memory. It learned last year's handbook (and a couple of confident
  inventions) in training, and when a question matches something it
  "remembers", it answers from memory instead of from the context.
  Otherwise it's the extractive generator.

The third one is the important one. Real models do this: they're
trained on a huge amount of text, and the context you retrieve
competes with everything they already believe. Faithfulness, which we
measure in section 3, exists to catch exactly that.

## 1. An evaluation set worth the name

```
  dev: questions                                         -> 18  (direct 6, paraphrase 3, identifier 2, sibling 3, unanswerable 4)
  test: questions                                        -> 27  (direct 4, paraphrase 6, identifier 4, sibling 3, two-section 2, messy 4, unanswerable 4)
  '150' (gold section: Plans > Pay as you go) is a substring of -> Plans > Monthly plan
```

Forty-five questions, and four decisions behind them.

**A split.** The **dev** set is lesson 042's twelve plus six we wrote
while building today's generators. We look at it as often as we like.
The **test** set was written separately, in one sitting, without
running anything, and it's scored once, at the end. Same rule as lesson
032's sealed test, for the same reason.

**Slices.** Every question gets a label for *what kind* of hard it is:
**direct** (uses the handbook's own words), **paraphrase** (says "kids"
where the handbook says "16 years old"), **identifier** (an error code),
**sibling** (the annual plan, when the monthly plan says nearly the
same thing), **two-section** (needs two passages, or a calculation),
**messy** (typos, no punctuation, the way people actually type into a
help box) and **unanswerable**. One overall score hides which kind is
failing; slices show it.

**Questions with no answer.** "Is there a student discount?" The
handbook doesn't say. The right response is to say so, and a pipeline
that answers *everything* scores zero on these. Real users ask them all
the time, and they're where a confident wrong answer does the most
damage. Eight of our 45 have no answer, on purpose.

**Labels by section, not by answer string.** Lesson 042 marked a chunk
relevant if it contained the gold answer string. That's quick, and it
breaks. The third line shows how: the correct total for a 20-minute
pay-as-you-go ride is KES 150 (50 to unlock plus 20 minutes at 5), and
the string "150" appears in exactly one chunk, the **monthly** plan,
inside "1500". The chunk that actually answers the question doesn't
contain "150" at all; you have to work it out. So each question records
the **section(s)** that answer it, chosen by a person reading the
handbook, plus a list of **facts** a correct answer must contain,
matched as whole words, so "150" doesn't match "1500" either.

Forty-five questions like these are about an hour of careful writing.
That's the real cost of evaluation, and it's the best hour you'll spend
on a RAG project.

## 2. Retrieval, measured on its own

Recall@k is now the share of the gold **sections** in the top k (for a
two-section question, both must be there for full credit), and MRR is 1
over the rank of the first gold section. Only the 37 questions that
have an answer count.

```
    retriever          recall@1 recall@3    MRR
    bm25                   0.85     0.92   0.90
    embedding              0.80     0.95   0.88
    hybrid                 0.88     0.97   0.93
    hybrid + rerank        0.93     0.97   0.96

    recall@3 by slice          direct  paraphrase  identifier     sibling two-section       messy
    bm25                         1.00        0.78        1.00        1.00        1.00        0.75
    embedding                    1.00        0.89        1.00        1.00        1.00        0.75
    hybrid                       1.00        1.00        1.00        1.00        1.00        0.75
    hybrid + rerank              1.00        1.00        1.00        1.00        1.00        0.75

    Misses at 3 for hybrid + rerank:
    [messy] refnd for a duble charge?
        top 3: Riding an e-bike | Who can ride | Plans > Monthly plan
```

![recall@3 by slice for four retrievers, and what happened to each question end to end](output/eval.png)

The ranking from lesson 042 survives on new questions: hybrid beats
either retriever alone, and reranking sharpens the top. The slices say
*where*. Apart from the messy slice, every miss is a **paraphrase**.
BM25 misses "Can kids use Mji Bikes?" (the handbook never says "kids")
and "Where do I leave the bike when a dock is down?" (it says
"offline"). The embedding misses a different one, "My daughter is 17",
which lands on the e-bike section. Each misses what the other finds,
and hybrid repairs all three.

Then there's **messy**, where every retriever is stuck at 0.75 because
of a single question: "refnd for a duble charge?". Two typos and no
retriever can see "refund" or "double". Lesson 042's exercise 2
predicted this; now there's a number on it. You only see it because
somebody wrote a messy question on purpose.

The more important finding is how **little** retrieval gets wrong
overall. With top 3, hybrid + rerank misses one of 37. If this pipeline
is giving bad answers, retrieval isn't the main reason. Hold that
thought.

## 3. Generation, measured on its own

To test a generator by itself, take retrieval out of the picture: hand
it the **gold sections**, perfect retrieval, and see what it does with
them. Whatever goes wrong now is the generator's fault.

Two scores per answer. **Correct**: does it contain the gold facts?
**Faithful**: is every sentence in it supported by the context it was
given? Those are different questions. An answer can be faithful and
wrong (it quoted the wrong sentence), or correct and unfaithful (the
model happened to remember the right fact). Faithfulness is the one
that tells you whether the system is doing what RAG promises: answering
**from the documents**.

Checking faithfulness needs a checker. Real systems use a second model
(an NLI model or an LLM judge) to ask "does this passage support this
sentence?". Ours is a few lines, in two versions. **v1**: every number
in the sentence must appear in the context, and at least 70% of its
words must appear in one context sentence (or the headings). **v2**
adds: that sentence must agree on negation, so "can be refunded"
against "cannot be refunded" fails.

```
    generator           correct  faithful v1  faithful v2  abstained
    extractive (042)      27/37        37/37        35/37       0/37
    grounded              29/37        37/37        37/37       5/37
    memory-prone          20/37        31/37        29/37       0/37
```

Even with **perfect retrieval**, the best generator gets 29 of 37. That
confirms section 2's hint: on this handbook, most of the errors are
generation's. Without this table you'd be tuning the retriever, and
it's already finding the right section 97% of the time.

The memory-prone generator loses 7 correct answers to its memory,
and the faithfulness columns catch most of them. But you shouldn't
trust a checker you haven't checked. So read what it actually decided:

```
    Checking the checker, part 1: memory-prone answers that differ from extractive ones
    WRONG  v1 UNFAITHFUL  v2 UNFAITHFUL  The annual plan costs KES 12,000 a year.
    WRONG  v1 UNFAITHFUL  v2 UNFAITHFUL  Report any damage in the app within 48 hours.
    WRONG  v1 UNFAITHFUL  v2 UNFAITHFUL  Report any damage in the app within 48 hours.
    right  v1 faithful  v2 faithful    E-bikes have a range of about 40 km.
    WRONG  v1 UNFAITHFUL  v2 UNFAITHFUL  Riders must be at least 18 years old.
    right  v1 faithful  v2 faithful    Each ride costs KES 50 to unlock.
    WRONG  v1 UNFAITHFUL  v2 UNFAITHFUL  Each ride costs KES 50 to unlock.
    WRONG  v1 faithful  v2 UNFAITHFUL  The annual plan can be refunded after the first 30 days.
    WRONG  v1 faithful  v2 UNFAITHFUL  The annual plan can be refunded after the first 30 days.
    WRONG  v1 UNFAITHFUL  v2 UNFAITHFUL  Each ride costs KES 50 to unlock.
```

Most rows are easy: last year's price (12,000) and deadline (48 hours)
aren't in the context, so the number check catches them. Two memories
happen to still be true (40 km, KES 50 to unlock); they're right *and*
supported, because the handbook says the same thing. And "Each ride
costs KES 50 to unlock" in answer to "The screen says E-71. Will the
bike unlock?" is a model answering a question nobody asked: unfaithful
to the E-71 passage, and correctly flagged.

The two refund rows are the interesting ones. "The annual plan can be
refunded after the first 30 days" reuses the handbook's own words
(annual, plan, refunded, first, 30, days) and says the **opposite** of
what it says. v1 sees the overlap and calls it faithful. That's the
classic weakness of word-overlap checkers, and why v2 exists.

But v2 has a cost too:

```
    Checking the checker, part 2: verbatim quotes that v2 calls unfaithful
    Q: Can I get a refund if I cancel the annual plan in the first month?
       A: Cancellations in the first 30 days get a pro-rated refund;
    Q: Can I get my money back for a yearly membership?
       A: Cancellations in the first 30 days get a pro-rated refund;
```

Those answers are **copied word for word** from the handbook, and v2
calls them unfaithful. The extractive generator cut at the semicolon;
the full sentence continues "...after that the plan cannot be
refunded", and v2 compares negation at the level of whole sentences.
A false alarm. Every automatic judge, including an expensive LLM judge,
makes errors in **both** directions. The cure isn't a perfect checker;
it's reading a sample of its verdicts by hand, every time you change it,
the way we just did. Twenty verdicts read carefully will tell you more
than a decimal place on a score you haven't looked inside.

## 4. End to end, and who to blame

Now the real thing: hybrid + rerank retrieval, top 3 chunks, into each
generator, on all 45 questions. For every answerable question we know
two facts: did retrieval get the gold sections into the top 3, and was
the answer right? That gives each mistake an owner: **gen. fault**
(retrieval found it, the answer is still wrong) or **ret. fault**
(retrieval missed, the answer is wrong).

```
                                -----------------answerable-----------------   unanswerable
    generator           right    right gen. fault ret. fault abstained unfaithful      abstained
    extractive (042)    27/45       27          9          1         0          2           0/8
    grounded            34/45       29          4          0         4          0           5/8
    memory-prone        20/45       20         16          1         0          6           0/8
```

Read it as a to-do list.

- For every generator, **gen. fault outnumbers ret. fault**, by 9 to 1
  for the extractive one. Work on generation first.
- The memory-prone generator has 16 generation faults, and 6 of its
  answers are flagged unfaithful. That's the shape of a model that isn't
  using its context: if you only had the "right" column, you might try a
  better retriever and see nothing move.
- The extractive and memory-prone generators answer **all eight**
  unanswerable questions. Grounded abstains on five.
- Grounded has **no** retrieval faults, though it got the same
  retrieval as the others. On the one miss, "refnd for a duble
  charge?", it **abstained** instead of answering from the wrong
  section. Abstaining is how a grounded system turns a retrieval
  failure into a handover instead of a wrong answer.

The extractive generator's 2 "unfaithful" are the two verbatim quotes
from section 3: the checker's false alarms, still there. Knowing that
is why we read the checker's output.

Here is everything the grounded generator didn't get right. Reading
every failure like this is the most useful ten minutes of any
evaluation:

```
    [identifier] E-17 won't go away. What now?
        abstained: The handbook doesn't say. I'll pass you to a person.
    [two-section] Which plan includes longer rides, monthly or annual?
        retrieved, answered wrong: It includes unlimited rides of up to 45 minutes each; after that, the pay-as-you-go minute rate appl
    [two-section] How much does a 20-minute pay-as-you-go ride cost in total?
        abstained: The handbook doesn't say. I'll pass you to a person.
    [paraphrase] Where do I leave the bike when a dock is down?
        retrieved, answered wrong: Push the bike fully into the dock and wait 10 seconds. If the code stays, try the next free slot.
    [messy] refnd for a duble charge?
        abstained: The handbook doesn't say. I'll pass you to a person.
    [messy] what happens if i ride through deep puddles
        abstained: The handbook doesn't say. I'll pass you to a person.
    [messy] my ebike battery is almost flat what do i do
        retrieved, answered wrong: E-bikes have a battery range of about 40 km on a full charge, less on hills or with a heavy load. Th
    [messy] bike wont unlock and screen says payment failed
        retrieved, answered wrong: The bike stays locked until a payment goes through.
    [unanswerable] Can I take my dog on a bike?
        answered, but there was nothing to answer: Items left in a bike basket are taken to the nearest staffed dock and kept for 14 days. Ask at the d
    [unanswerable] What time do staffed docks open?
        answered, but there was nothing to answer: Helmets are strongly recommended for everyone and are free to borrow at staffed docks.
    [unanswerable] How do I report a stolen bike?
        answered, but there was nothing to answer: If a bike is damaged while you are riding it, report the damage in the app within 72 hours. Cancella
```

Three groups, three different fixes. **Two-section** questions need
something a sentence-picker can't do: compare two passages, or do
arithmetic (that's a job for a tool, lesson 040, and for the
mini-project). **Messy** questions trip both the retriever and the
abstention rule; spelling correction or a model that reads past typos
would help. And the **unanswerable** ones it answered are all
near-misses: "stolen" retrieves "damaged", "staffed docks open"
retrieves the one sentence that mentions staffed docks. The context
covers most of the *words* in the question and none of its *point*.

Note also "bike wont unlock and screen says payment failed", marked
wrong because the answer lacks "Retry". A person might give it half
credit. Strict fact-matching is a choice, and you should know which
choice your scorer made.

**How the grounded generator decides to abstain.** Two rules. If the
question has an identifier (a word with a digit, like E-42) that's not
in the retrieved context, abstain: that's what catches "What does E-42
on the dock mean?". Otherwise, measure **coverage**: the share of the
question's words that appear in the context (exactly, or as a word with
the same meaning), weighting each word by how rare it is in the
handbook, with words the handbook never uses counted as rarest of all.
Abstain if coverage is below a threshold, tau. tau was chosen on dev:

```
      tau  answerable right  answerable abstained  unanswerable abstained
     0.00             14/14                  0/14                    1/4
     0.30             14/14                  0/14                    2/4
     0.40             14/14                  0/14                    3/4
     0.45             14/14                  0/14                    4/4
     0.50             14/14                  0/14                    4/4
     0.60             13/14                  1/14                    4/4
     0.70             13/14                  1/14                    4/4
```

0.45 and 0.50 are both perfect on dev. We took 0.45, which leaves a
little room on the side where we'd start turning away real questions.
Perfect on dev. Hold that thought too.

## 5. How sure are we?

Every score so far is a count out of a few dozen questions. Some
honesty about what that means. Intervals are 95% percentile bootstraps
over questions; differences use a **paired** bootstrap (both systems
scored on the same resampled questions), lesson 032's idea again.

```
  extractive (042): dev right                            -> 13/18 = 72%  [50%, 89%]
  extractive (042): test right                           -> 14/27 = 52%  [33%, 70%]
  grounded: dev right                                    -> 18/18 = 100%  [100%, 100%]
  grounded: test right                                   -> 16/27 = 59%  [41%, 78%]
  memory-prone: dev right                                -> 9/18 = 50%  [28%, 72%]
  memory-prone: test right                               -> 11/27 = 41%  [22%, 59%]
  grounded: unanswerable abstained, dev | test           -> 4/4 | 1/4
  grounded: answerable right, dev | test                 -> 14/14 | 15/23
  test: grounded minus extractive (042)                  -> +7%  [-7%, +22%]  (differ on 4 of 27)
  test: grounded minus memory-prone                      -> +19%  [+0%, +37%]  (differ on 7 of 27)
  95% interval half-width at 59%, n = 27                 -> +-19%
  95% interval half-width at 59%, n = 100                -> +-10%
  95% interval half-width at 59%, n = 400                -> +-5%
```

**Dev flatters.** The grounded generator is 18 of 18 on dev and 16 of 27
on test. Every generator drops from dev to test, and the one we tuned
most drops most. The abstention line says exactly where: tau was chosen
to catch all four dev unanswerables, and it catches **one** of the four
on test. Four questions can't tell you where a threshold belongs; they
can only tell you a threshold that fits those four. The 100% interval
[100%, 100%] is a bootstrap being honest about its limits: resample 18
right answers and you always get 18. (A useful rule of thumb, the "rule
of three": zero failures in n tries still allows a failure rate up to
about 3/n, so 18 of 18 is consistent with a true error rate of 17%.)

**The test set is small.** With 27 questions, a score of 59% comes with
roughly plus or minus 19 points. Grounded beats extractive by 7 points
on test, but the paired interval crosses zero: they differ on only 4
questions, and that's not enough to call. Grounded against memory-prone
is a clearer gap, +19 points, with the interval just touching zero.
The last three lines are the planning rule: to see a 10-point
difference reliably, you want a hundred or more questions; to see 5,
several hundred. Paired comparisons help a lot, because most questions
are answered the same way by both systems and only the disagreements
carry information.

What this does **not** mean is that 45 questions were a waste. They
found every failure in section 4, and they'd catch a regression that
broke ten answers. Small eval sets are for **finding problems** and
catching big regressions; large ones are for **ranking** close
systems. Know which job you're asking yours to do.

## What to remember

- Write the eval set **before** you trust a score: dev and test split,
  slices for each kind of hard, unanswerable questions on purpose, and
  gold labels by **section**, not by answer string.
- Measure **retrieval** alone (recall@k, MRR, by slice), **generation**
  alone (correctness and faithfulness with gold context), then end to
  end with every mistake assigned to retrieval or generation. That's
  what tells you which half to fix.
- **Faithfulness** asks "is every claim backed by the context?", which
  is not the same as "is it right?". It's the metric that catches a
  model answering from memory.
- Check the checker. Word overlap misses negation; adding a negation
  rule caused false alarms. Read a sample of verdicts by hand.
- A system that can't **abstain** scores zero on unanswerable questions.
  Thresholds tuned on a handful of examples don't transfer.
- Put intervals on everything. Small sets find problems; big sets rank
  systems.

## What to do now

1. Run `lesson.py`, look at `output/eval.png`, and read section 4's
   failure list against the handbook. Would you mark any of them
   differently?
2. Do the exercises in [`exercises.md`](exercises.md).
3. Next: lesson 044, **Mini-project: a grounded assistant**. Everything
   from 040 to 043 in one piece: a small assistant that retrieves,
   answers, calls a tool when it needs to compute, and hands over when
   it can't, with an evaluation report, not just a demo.
