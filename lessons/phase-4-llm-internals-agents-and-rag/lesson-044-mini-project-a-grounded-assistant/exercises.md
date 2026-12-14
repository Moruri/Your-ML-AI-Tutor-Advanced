# Lesson 044 - Exercises

Two quick checks, two hands-on experiments, an optional puzzle, and the
deliverable: your own track, end to end.

Activate your venv. For the hands-on tasks, copy the lesson folder's
`lesson.py` **and** lesson 042's `handbook.md` somewhere of your own and
edit the copy (the script looks for `handbook.md` next to itself
first). From the repo root:

```bash
mkdir -p my_work_044
cp lessons/phase-4-llm-internals-agents-and-rag/lesson-044-mini-project-a-grounded-assistant/lesson.py my_work_044/
cp lessons/phase-4-llm-internals-agents-and-rag/lesson-042-advanced-rag-chunking-hybrid-retrieval-and-reranking/handbook.md my_work_044/
cd my_work_044
python lesson.py
```

A full run takes a couple of seconds (track B is skipped in your copy,
since there are no lesson folders next to it). The useful pieces:
`Index(doc)` builds everything retrieval needs from one version of the
handbook; `Assistant(ix, tau=..., spelling=..., tool=..., guard=...)`
is callable and returns `(answer, ids, trace)`; `evaluate(system,
items)` scores a system on `DEV` or `TEST`; `summary(rows)` gives the
counts and the cost; `COST` holds the price of each outcome, and `TAU`
the threshold.

The sealed test in section 5 has been used. In your copy it still
prints, and that's fine for learning, but notice the temptation: every
change you make, you'll want to check it there. That's exactly the habit
a sealed test exists to stop.

---

## 1. Spot the cheat

Each of these evaluations has a flaw. Name it, and say which way it
biases the result.

a) The threshold tau is chosen as the value with the lowest cost on the
   30 test questions.
b) After seeing the assistant fail on some questions, the developer
   writes the test set, avoiding "unfair" phrasings.
c) The 9 unanswerable test questions are dropped "because no assistant
   could answer them anyway".
d) The cost of a wrong answer is set to 2 after the results came in,
   "since 4 seemed harsh".
e) The spelling corrector's vocabulary is built from the handbook *and
   the test questions*.

<details>
<summary>Check yourself</summary>

a) **Tuning on the test.** The chosen tau is the one that happens to
suit those 30 questions, so the test cost is optimistic, and there's no
honest estimate left. Tune on dev; open the test once.

b) **A test shaped by the system.** The test should look like real
traffic, and real traffic doesn't avoid your weaknesses. Biased
towards the assistant. Wanjiru's team wrote theirs before it existed.

c) **Removing the hard part.** Unanswerables are where the baselines
lose and where wrong answers do the most damage. Dropping them flatters
any system that answers everything (naive RAG would look far better)
and hides the value of abstaining.

d) **Moving the goalposts.** The cost decides tau and the ship decision
(exercise 3 shows how much). Changing it after the fact, in the
direction that helps, makes the result say whatever you wanted.
Biased towards shipping.

e) **Leakage.** The corrector would map test typos to words that exist
only because the test put them there. Subtle, and it inflates the
messy slice.

</details>

---

## 2. The cost, by hand

a) Check the assistant's test cost of 53 from its counts (14 right, 16
   handover, 0 wrong) and lesson 043's pipeline's 120 (15, 8, 7).
b) Lesson 043's pipeline gets *more* right answers on the test than the
   assistant. At what cost of a wrong answer would it tie with
   "everyone to a person" on the test?
c) Why use cost at all, instead of reporting accuracy and leaving the
   rest to the reader?

<details>
<summary>Check yourself</summary>

a) Assistant: (14 x 0 + 16 x 1 + 0 x 4) / 30 = 16/30 = **53** per 100.
043: (15 x 0 + 8 x 1 + 7 x 4) / 30 = 36/30 = **120** per 100.

b) Tie when 8 + 7w = 30, so w = 22/7, **about 3.1**. If a wrong answer
cost Mji Bikes less than about three handovers, lesson 043's pipeline
would beat no assistant; at 4, it doesn't. Whether an assistant is
worth having at all rests on that one number.

c) Because **accuracy treats all mistakes alike**, and the reader can't
weigh them. "50% right" sounds the same whether the rest were handed
over or answered wrongly, and those are completely different products.
A cost, agreed with the user before the results, turns three counts
into one decision. Always show the counts too, so a reader who'd price
things differently can redo the sum.

</details>

---

## 3. Hands-on: what if a wrong answer cost more, or less?

Change `COST = {"right": 0, "handover": 1, "wrong": 4}` so a wrong
answer costs **2**, and run. Then **10**. Section 2 prints the tau that
dev would choose; if it differs from `TAU`, set `TAU` to it and run
again. Predict first: which way does tau move, and does the assistant
still beat "everyone to a person"?

<details>
<summary>What you should see</summary>

```
wrong = 2    tau still 0.7. Dev: assistant 49, grounded (043) 51,
             everyone to a person 100.
wrong = 10   at tau = 0.7, dev: assistant 102 (worse than no assistant!)
             dev picks tau = 0.9. Then dev: assistant 22 right, 21 handover,
             2 wrong, cost 91; test: 8 right, 22 handover, 0 wrong, cost 73,
             assistant minus everyone to a person -27 [-43, -10]
```

At a cost of 2, mistakes are cheap, and lesson 043's pipeline, which
answers more, nearly catches up (51 against 49): a business that minds
wrong answers less should accept more of them.

At 10, the tau we chose is no longer good enough: 3 wrong answers on
dev cost more than the 26 right ones save. The fix is more caution,
tau = 0.9, which answers only 22 dev questions right, but makes so few
mistakes that it still beats having no assistant. On the test it would
save 27 per 100 instead of 47.

The lesson: the threshold isn't a property of the model. It's a
property of **the model and the cost of being wrong together**, and the
same assistant can be right to ship for one business and wrong for
another. That's why the cost is in the plan, written down first.

</details>

---

## 4. Hands-on: break the tool

The fare tool fires whenever a question asks what an N-minute ride
costs and the pay-as-you-go section was retrieved. Ask the assistant
(add a few lines at the end of your copy):

```python
for q in ["How much does a 20-minute ride cost on the monthly plan?",
          "I'm on the annual plan. What does a 50-minute ride cost?"]:
    print(q)
    print("    ->", assistant(q)[0])
```

Predict what it says, run it, then fix `fare_tool` so it only answers
when it should.

<details>
<summary>What you should see</summary>

```
How much does a 20-minute ride cost on the monthly plan?
    -> A ride of 20 minutes on pay as you go costs KES 150: KES 50 to unlock plus 20 minutes at KES 5 per minute.
I'm on the annual plan. What does a 50-minute ride cost?
    -> A ride of 50 minutes on pay as you go costs KES 300: KES 50 to unlock plus 50 minutes at KES 5 per minute.
```

Both are **wrong, confident and faithful to their sources**. The
monthly plan includes rides up to 45 minutes, so the first ride costs
nothing extra; the annual plan includes rides up to 60 minutes. The
tool did exactly what it was built to do, on a question it wasn't built
for. The trace shows the problem at once: `tool: fare(50 + 5 x 20 =
150)` on a question that names a plan.

A minimal fix: at the top of `fare_tool`, refuse when the question
mentions a plan:

```python
    if {"monthly", "annual", "yearly", "member", "members", "membership"} & set(tokens(query)):
        return None                              # the tool only knows pay-as-you-go prices
```

Now both questions are handed over (the numbers 20 and 50 aren't in
the retrieved text, so the identifier rule catches them), and nothing
on dev or the test changes. A better fix is a tool that knows each
plan's included minutes, read from the handbook like the rates are.

Two things to take away. Neither question is in the dev or test set,
so **no metric in this lesson would have found it**: you find this kind
of bug by reading the tool's contract and asking what it says yes to
that it shouldn't (lesson 041's habit). And when you find one, **add
the questions to dev**, so the next change can't quietly bring it back.

</details>

---

## 5. Optional puzzle: the "this didn't help" button

The write-up proposes a "this didn't help" button. After a month, 2% of
answers have been marked. Is the assistant's wrong-answer rate about
2%?

<details>
<summary>One answer</summary>

Almost certainly not, and probably in the dangerous direction.

- **Most people don't click.** Feedback buttons get used by a small,
  unusual fraction of users, so 2% of answers flagged is a floor on
  dissatisfaction, not a measure of it.
- **The worst errors don't get flagged.** A rider told "report damage
  within 72 hours" on a monthly plan (where it's 24) thinks the answer
  *helped*. They find out it was wrong days later, if ever. Plausible,
  confident wrong answers are exactly the ones a button can't see.
- **Flags mix things up.** "Didn't help" also means "I didn't like the
  rule", "too long" or "I wanted a person".

That's why the write-up also asks the team to review **a random 20 a
week**: a random sample, labelled by people who know the handbook, is
the only unbiased estimate of the wrong-answer rate. Twenty a week is
eighty in the pilot, enough to tell a 2% rate from a 10% one. And
every one of those reviewed questions is a new, real-traffic question
for next quarter's test set.

</details>

---

## 6. The deliverable: your own track

Do track A again with your own improvement, or track B on your own
documents, end to end, following "How your write-up will be judged" in
the README.

If you stay with track A, good candidates:

- **A plan-aware fare tool** (exercise 4's better fix), then measure
  it on new questions you write *before* building it.
- **Recover the seven handovers** from section 5 without adding wrong
  answers: a synonym list, or a real embedding model if you have one
  available. Judge it on new inbox-style questions, since the test is
  used.
- **A comparison tool** for "Which plan includes longer rides?".

If you choose track B, the starter in section 7 already loads Markdown
and ranks sections with BM25. Write the plan and the 40 questions
first. You'll be tempted to skip the unanswerable ones, because they
feel like a trick. Don't. They're the reason the assistant in track A
was worth shipping.

A good write-up fits on one screen and could be forwarded, unchanged,
to the person who asked the question.
