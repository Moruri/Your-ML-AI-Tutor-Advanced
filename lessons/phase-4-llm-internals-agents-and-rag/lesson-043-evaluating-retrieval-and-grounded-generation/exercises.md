# Lesson 043 - Exercises

Three quick checks, two hands-on experiments, and an optional puzzle.
Predict first, then run.

Activate your venv. For the hands-on tasks, copy the lesson folder's
`lesson.py` **and** lesson 042's `handbook.md` somewhere of your own and
edit the copy (the script looks for `handbook.md` next to itself first).
From the repo root:

```bash
mkdir -p my_work_043
cp lessons/phase-4-llm-internals-agents-and-rag/lesson-043-evaluating-retrieval-and-grounded-generation/lesson.py my_work_043/
cp lessons/phase-4-llm-internals-agents-and-rag/lesson-042-advanced-rag-chunking-hybrid-retrieval-and-reranking/handbook.md my_work_043/
cd my_work_043
python lesson.py
```

A full run takes about a second. The useful pieces: `EVAL` is the
evaluation set, one tuple per question: `(question, gold sections,
facts, slice, split)`. `RETRIEVERS[name](query)` returns every chunk
id, best first; `best` is the hybrid + rerank one. `extractive`,
`grounded` and `memory_prone` each take `(query, ids)` and return an
answer. `correct(answer, facts)` and `faithful(answer, ids,
check_negation)` are the two scorers. `run(generator, items, k)` does
the end-to-end pass, and `TAU` is the abstention threshold.

---

## 1. Score it by hand

a) A two-section question has gold sections {Monthly plan, Annual
   plan}. Retriever X returns [Monthly plan, Who can ride, Annual plan,
   ...]. Retriever Y returns [Riding an e-bike, Annual plan, Monthly
   plan, ...]. Give recall@1, recall@3 and MRR for each, using this
   lesson's definitions.
b) Section 5 says a score of 59% on 27 questions is good to about plus
   or minus 19 points. Check it with the normal approximation,
   1.96 x sqrt(p(1 - p) / n).
c) Roughly how many questions would you need for plus or minus 5
   points at the same accuracy?

<details>
<summary>Check yourself</summary>

a) **X:** recall@1 = 1/2 = 0.5 (only Monthly is in the top 1), recall@3
= 2/2 = 1.0, MRR = 1/1 = 1.0 (the first gold section is at rank 1).
**Y:** recall@1 = 0, recall@3 = 1.0, MRR = 1/2 = 0.5. Same recall@3,
very different first impressions, which is why we keep more than one
number.

b) sqrt(0.59 x 0.41 / 27) = sqrt(0.00896) = 0.0947, times 1.96 =
**0.186**, about 19 points.

c) Solve 1.96 x sqrt(0.59 x 0.41 / n) = 0.05: n = 3.84 x 0.242 / 0.0025
= **about 370**. Halving the interval costs four times the questions.

</details>

---

## 2. Which number would catch it?

For each problem, say which measurement from this lesson would show it
first: retrieval recall@k, correctness with gold context, faithfulness,
abstention on unanswerable questions, or the dev/test gap.

a) The model answers "What's the late fee?" with a fee from a
   competitor's website it saw in training.
b) A new chunking scheme splits every error-code section in half.
c) The assistant invents opening hours when asked about a dock that
   isn't in the handbook.
d) You tuned your prompt for two weeks on the same 30 questions and the
   score went from 70% to 95%.
e) The right passage is always retrieved, but the model summarises it
   and drops the number the user asked for.

<details>
<summary>Check yourself</summary>

a) **Faithfulness.** The fee isn't in the retrieved context, so the
number check fails. Correctness would only catch it if the eval set
happens to include that question and the competitor's fee is wrong.

b) **Retrieval recall@k**, in the identifier slice. Generation scores
would drop too, but only recall tells you it's upstream.

c) **Abstention on unanswerable questions.** If your eval set has none,
nothing catches it, which is the argument for writing them.

d) **The dev/test gap.** 95% on the questions you tuned on says little.
Score a fresh test set once; expect it to be lower (section 5's
grounded generator went from 18/18 to 16/27).

e) **Correctness with gold context.** Retrieval is perfect and the answer
is faithful (everything it says is in the passage), but it's missing the
fact. That's a generation fault, and the "gen. fault" column would grow.

</details>

---

## 3. Diagnose it

Say what's most likely going on, and what you'd check or change.

a) Your faithfulness score is 99%, but users report wrong answers every
   day.
b) After switching the faithfulness checker to an LLM judge, scores
   jumped from 80% to 96% overnight. Nothing else changed.
c) Recall@3 is 0.98, answers are 60% correct, and the generator gets
   90% when you hand it the gold passage.
d) Your system abstains on 40% of real user questions. The eval set
   says it abstains on 5%.

<details>
<summary>Check yourself</summary>

a) Faithful isn't the same as **correct**. The model may be quoting the
wrong passage faithfully (right topic, wrong instance, lesson 042), or
retrieval is returning outdated documents that the model is loyal to.
Look at correctness with gold context, and at recall@k by slice.

b) The **judge** changed, not the system. LLM judges are often lenient
(they reward fluent, plausible answers) and can be swayed by answer
length or style. Hand-label 30 to 50 verdicts from both checkers and
see which agrees with people, as in section 3's "checking the checker".

c) The two halves are each fine alone, so look at what's **different**
end to end: the generator sees the top 3 chunks instead of just the
gold one, and the extra chunks distract it (the wrong sentence wins).
Exercise 5 shows the effect of k. Try fewer chunks, or rerank harder.

d) The eval set isn't like real traffic: probably too clean (no messy
questions) or too easy. Sample real questions, label them, and add them
as a slice. The threshold may also have been tuned on too few
unanswerables (section 4 tuned it on four).

</details>

---

## 4. Hands-on: move the threshold

Change `TAU = 0.45` to `0.3`, then to `0.6`. For each, predict the
grounded row of section 4's table and the two "grounded: ... dev |
test" lines of section 5, then run.

<details>
<summary>What you should see</summary>

```
TAU = 0.3   grounded 32/45: right 29, gen. fault 5, ret. fault 1, abstained 2 | unanswerable 3/8
            unanswerable abstained dev | test 2/4 | 1/4    answerable right 14/14 | 15/23
TAU = 0.45  grounded 34/45: right 29, gen. fault 4, ret. fault 0, abstained 4 | unanswerable 5/8
            unanswerable abstained dev | test 4/4 | 1/4    answerable right 14/14 | 15/23
TAU = 0.6   grounded 32/45: right 25, gen. fault 3, ret. fault 0, abstained 9 | unanswerable 7/8
            unanswerable abstained dev | test 4/4 | 3/4    answerable right 13/14 | 12/23
```

The total barely moves (32, 34, 32) and hides a real trade. Going up
from 0.45 to 0.6 catches two more unanswerables (both on test) and gives
up four answerable questions it was getting right. Going down to 0.3
answers four more questions, and all four answers are wrong: two
questions that had no answer, plus two that did (one of them "refnd",
answered from the wrong section, now a retrieval fault).

Which setting is *better* depends on what a wrong answer costs compared
with a handover, and that's a business question, not a metric. A bike
share might prefer handing over (0.6); a FAQ widget nobody relies on
might prefer answering (0.3). Lesson 044 makes that cost explicit.

</details>

---

## 5. Hands-on: how many chunks should the generator read?

In `run`, change the default `k=3` to `k=1`, then to `k=5` (the table
heading will still say "top 3"; ignore it). Predict section 4's table
first.

<details>
<summary>What you should see</summary>

```
k = 1   extractive 27/45: right 27, gen. fault 7, ret. fault 3
        grounded   36/45: right 29, gen. fault 2, ret. fault 1, abstained 5 | unanswerable 7/8
        memory     20/45: right 20, gen. fault 14, ret. fault 3, unfaithful 8
k = 3   extractive 27/45: right 27, gen. fault 9, ret. fault 1
        grounded   34/45: right 29, gen. fault 4, ret. fault 0, abstained 4 | unanswerable 5/8
        memory     20/45: right 20, gen. fault 16, ret. fault 1, unfaithful 6
k = 5   identical to k = 3
```

With **one** chunk, retrieval faults go up (the two-section question
can't be fully retrieved with k = 1, by definition) and generation
faults go down: fewer distracting sentences to pick from. The grounded
generator does *best* at k = 1, because it abstains on seven of eight
unanswerables: with less context, less of an off-topic question is
"covered" by accident.

k = 5 changes nothing, because the reranked top 3 already holds the
right chunk, and chunks 4 and 5 never beat it.

So "more context is safer" is not a law. More context raises recall and
gives the generator more ways to go wrong, and the end-to-end numbers
are the only way to see the balance. On real systems with real models
this is often the most valuable knob to measure.

</details>

---

## 6. Optional puzzle: let a model write the test?

Writing 45 questions by hand is slow. A colleague suggests asking a
language model to read the handbook and write 500 question-and-answer
pairs, then grading your system with another language model. Faster,
bigger, and the intervals in section 5 get much narrower. What could go
wrong?

<details>
<summary>One answer</summary>

Several things, and most of them make the score look **better** than it
is.

- **Questions that copy the document.** A model reading a passage tends
  to write questions in that passage's own words. That's the "direct"
  slice, the one every retriever gets right. You'd get almost no
  paraphrase, messy or two-section questions, which is where section 2
  and section 4 found every interesting failure.
- **No unanswerable questions**, unless you ask for them, because the
  model is writing *from* the handbook.
- **Gold answers that are wrong**. A few percent of generated pairs
  will be, and nobody checks 500.
- **A judge with the same blind spots** as the system it's judging,
  especially if they're the same family of model.
- **A narrow interval around the wrong number.** 500 questions do cut
  the noise, but they don't fix the bias. You become very sure of a
  score that doesn't describe real users.

Generated questions are fine as an *extra* slice, after you've read a
sample and fixed the bad ones. The questions written by people, ideally
copied from real users, stay the backbone, and a hand-checked sample of
the judge's verdicts stays the check on the judge.

</details>
