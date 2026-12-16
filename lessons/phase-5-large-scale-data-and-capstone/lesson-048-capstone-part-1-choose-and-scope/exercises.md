# Lesson 048 - Exercises

Two quick checks, one hands-on experiment, your own plan, and an
optional puzzle. Exercise 4 is the one that matters: it's part 1 of
your capstone.

Activate your venv. For the hands-on task, copy the lesson's `lesson.py`
somewhere of your own and edit the copy. From the repo root:

```bash
mkdir -p my_work_048
cp lessons/phase-5-large-scale-data-and-capstone/lesson-048-capstone-part-1-choose-and-scope/lesson.py my_work_048/
cd my_work_048
python lesson.py
```

A full run takes a couple of seconds. The useful pieces: `A` is a dict
of numpy arrays, one per column of `capstone_data.csv`; `TR`, `VA` and
`TE` are the train, validation and test masks; `RUBRIC`, `CANDIDATES`
and `PLAN` are plain dicts you can edit; `brier`, `auc` and
`recall_at_k(p, y, days, k=20)` are the metrics.

---

## 1. Spot the leak

A capstone predicts whether a customer will cancel their subscription
**in the next 30 days**, with the prediction made on the first of each
month. Which of these features are safe, and which leak?

a) Number of logins in the previous 30 days.
b) Whether the customer has an open support ticket today.
c) `days_until_cancellation`, set to 999 for customers who never cancel.
d) The customer's plan price, taken from the current database.
e) Total spend this calendar month, from the finance table.
f) Whether a "we're sorry to see you go" email was sent.

<details>
<summary>Check yourself</summary>

**Safe:** a and b, as long as both are computed as of the first of the
month.

**Leaks:** c is the label in disguise (it's under 30 exactly when the
label is 1). e covers the month you're predicting, so cancelling
customers spend less in it. f is sent *because* they cancelled.

**d is the sneaky one.** "The current database" holds today's price,
not the price on the first of the month that's being predicted. If
customers who cancel are moved to a cheaper plan first, or the price of
a plan changed last year, today's price carries information from the
future. The fix is a **point-in-time** lookup: the value as it was at
prediction time, which needs history, not a current snapshot. Many
real leaks are this kind: a perfectly reasonable column, read at the
wrong moment.

</details>

---

## 2. Make it measurable

Rewrite each goal as a plan line with a unit, a metric, a baseline and
a success rule.

a) "Build a good recommender for the bookshop."
b) "See if the new onboarding flow helps."
c) "Make a RAG assistant for our team wiki that gives accurate answers."

<details>
<summary>One set of answers</summary>

a) **Unit:** one customer at the moment of a visit. **Metric:** recall
at 10 of the books they buy in the next 30 days, on the last month of
data (a time split). **Baseline:** the 10 bestsellers of the previous
month (lesson 015's popularity baseline, which is hard to beat).
**Success:** higher recall at 10 than popularity, with a bootstrap
interval by customer above 0.

b) **Unit:** one new user. **Metric:** share still active on day 14.
**Baseline:** the old flow, in a randomised split (lesson 007), or a
difference-in-differences if the change already went out to everyone
(lesson 009). **Success:** a difference whose interval excludes zero,
with the sample size worked out first so that the smallest effect worth
having is detectable.

c) **Unit:** one question. **Metric:** on 50 real questions with
answers written by someone who knows the wiki, the share answered
correctly *and* citing a page that supports the answer (lesson 043's
faithfulness). **Baseline:** BM25 retrieval plus the same prompt, no
reranking. **Success:** higher correct-and-grounded rate than the
baseline, and an "I don't know" on the 10 questions that the wiki
can't answer.

In each case, the vague word ("good", "helps", "accurate") became a
number with a comparison attached. If you can't do that for your own
project, it isn't scoped yet.

</details>

---

## 3. Hands-on: change the alert budget

Operations says the van might manage 10 docks a day, or with a second
van, 40. In your copy, change the default `k=20` in `recall_at_k` and
the `20` in the `ceiling = ...` line, run with 10 and then 40, and
predict first: does the logistic regression's share of the achievable
recall go up or down as the budget grows?

<details>
<summary>What you should see</summary>

```
budget   dock x hour table   logistic   perfect foresight   logistic / perfect
10/day               12.8%      20.5%               35.2%                 58%
20/day               23.1%      35.9%               54.6%                 66%
40/day               48.4%      63.0%               79.9%                 79%
```

The share of the achievable goes **up** with the budget. A small budget
asks the model to pick the very top dock-hours of each day, which is
the hardest part of the ranking. A bigger budget forgives mistakes near
the top. So the same model looks very different depending on a number
that has nothing to do with it, which is why the budget belongs in the
plan, agreed with whoever runs the van, before you tune anything. (The
plan's risks section already says so.)

Note also that Brier score didn't change at all. It judges the
probabilities, not any particular budget, which is a good reason it's
the primary metric: it can't be gamed by choosing k.

</details>

---

## 4. Your capstone plan

This is the real exercise, and the first deliverable of your capstone.
In your `my_work_048` folder:

a) **Choose.** Replace `CANDIDATES` with three to five ideas of your
   own, score them, and write the question that could sink each one.
   Spend ten minutes trying to answer the top candidate's question
   before you commit. If it sinks, take the next one.

b) **Plan.** Replace the fields in `PLAN` with yours: question, unit,
   lead time (if it's a prediction), the decision it supports, the
   primary and operational metrics, two or three baselines, a success
   rule with an interval, and how the test set is held out.

c) **Data.** Get or generate the data, split it (by time, by user, or
   by whatever your model will meet next), fingerprint the test set,
   and write a data card with the same fields as `data_card.json`,
   including which columns are known at prediction time.

d) **Baselines.** Compute your baselines on validation, and roughly
   how big a gain your test set can detect.

e) **Write `plan.md`**, including **out of scope** and **risks**. One
   page is plenty. If it runs to three, the project is too big for
   three sessions; cut it until it fits.

<details>
<summary>A checklist before you call part 1 done</summary>

- [ ] Someone else could read `plan.md` and tell you, after part 2,
      whether you succeeded, without asking you anything.
- [ ] The primary metric is one number, and lower or higher is clearly
      better.
- [ ] There's at least one baseline you could implement in ten minutes,
      and you have its number on validation.
- [ ] The test set exists, you haven't computed anything on it, and its
      fingerprint is written down.
- [ ] Every feature is on the "known at prediction time" list, and
      you've checked at least the suspicious ones.
- [ ] You know roughly how small an improvement your test set can see.
- [ ] Out of scope has at least two lines.
- [ ] You still want to know the answer.

If you're using the example dataset instead of your own, the plan is
written for you, but do d) again with a fresh pair of eyes: is the
logistic baseline really the strongest simple thing? (Try adding the
dock as a one-hot feature, on validation only.)

</details>

---

## 5. Optional puzzle: the metric that peeks

"Recall at 20 alerts a day" takes all 180 of a day's dock-hour
predictions and picks the 20 highest. But predictions are made hour by
hour, and the van has to be sent at 08:00 without knowing what the
model will say at 17:00.

a) In what sense does the metric peek at the future?
b) Does it flatter the model, or the baseline, or both?
c) Write a version that a real dispatcher could actually follow.

<details>
<summary>One answer</summary>

a) Choosing "the top 20 of the day" needs every score from the day,
including ones from hours that haven't happened yet. A real dispatcher
at 08:00 has to decide whether this alert is in the top 20 without
seeing the rest.

b) Both, but not equally. Any model gets to spend its budget perfectly
across the day, which no real policy can, so all the recall numbers are
optimistic, including perfect foresight's ceiling. Models whose scores
vary a lot through the day gain the most from hindsight, so the
comparison between them can shift too. That's fine for comparing models
in a first pass, and wrong as a promise to operations.

c) A **threshold policy**: send the van whenever the predicted
probability is above some t, at most 20 times a day, first come first
served. Choose t on the training weeks (for example, the value that
would have produced about 20 alerts on an average day), then measure
recall on validation by walking through each day hour by hour. It will
score lower than the hindsight version, and it's the number you can
actually promise. Put it in the plan as the operational metric, and
keep the hindsight version as a diagnostic.

This is the same lesson as section 4's leaky feature, in a new place:
a metric can leak the future just as a feature can. For every number
in your plan, ask what you'd have known at the moment the decision was
made.

</details>
