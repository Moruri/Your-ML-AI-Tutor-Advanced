# Lesson 048 - Capstone, part 1: choose and scope

**Phase 5 - Large-scale data and the advanced capstone** | Week 5, Day 2 | Wednesday 2026-12-16

> **Goal:** Pick an advanced project, write a measurable plan, and
> gather or generate the data.

Time: about 75 minutes to read and run, then as long as your own plan
takes (an evening is about right). Needs only the standard library,
`numpy` and `matplotlib`, downloads nothing, and the script runs in a
couple of seconds on a laptop CPU.

---

This is where the track hands over to you. The last three lessons are
one project, chosen and built by you, using whatever from the last
forty-seven lessons fits it. Part 1, today, is choosing and scoping.
Part 2 (lesson 049) is building it and beating a baseline honestly,
with uncertainty and failure cases. Part 3 (lesson 050) is shipping a
small version, writing it up, and listing what you'd do with more time.

Part 1 is the part people rush, and it's where most projects are
quietly decided. A project with no clear metric can't fail, which also
means it can't succeed. A project whose test set you've already looked
at will flatter you. A project that needs data you don't have yet
spends its first two sessions waiting. None of that shows up until part
2, when it's too late to fix cheaply.

So today you'll make the decisions that are cheap now and expensive
later: what to build, what "it worked" will mean, what the data is and
how it's split, and what number you have to beat. To make each step
concrete, the script works through all of them for one example
capstone, an early warning for Mji Bikes docks that are about to run
out of bikes, with real numbers. Then you do the same for yours.

## How to follow along

Venv active, `python` in the repo root:

```bash
python lessons/phase-5-large-scale-data-and-capstone/lesson-048-capstone-part-1-choose-and-scope/lesson.py
```

It writes four files into `output/`: the example project's data
(`capstone_data.csv`), its data card (`data_card.json`), its plan
(`plan.md`) and `scoping.png`. Everything is seeded, so your numbers
should match these.

If you don't have a dataset of your own in mind, the example is a
perfectly good capstone: take `capstone_data.csv` and its plan into
parts 2 and 3, and spend your effort on beating the baseline. But read
section 1 first; you might find you do have a project you care about
more.

## 1. Choose

Most people pick a project by excitement and regret it by session two.
Excitement matters (it's on the rubric), but so do five duller
questions. The script scores five candidates from 1 to 5 on six
weighted questions:

| Question | Weight | Why |
|----------|--------|-----|
| Can you have the data this week? | 3 | No data, no project. |
| Is there a metric you can compute? | 3 | Otherwise "it worked" is a feeling. |
| Is there a simple baseline? | 2 | A number to beat keeps you honest. |
| Does it fit in three sessions? | 3 | It has to finish. |
| Does it use two or more phases? | 2 | It's an *advanced* capstone. |
| Do you care about the answer? | 2 | You'll be debugging it at 22:00. |

```
    candidate                             score   the question that could sink it
    Dock-empty early warning                91%   can we predict an empty dock early enough to act on it?
    Grounded rider-FAQ assistant            73%   is there a test set of real questions with known answers?
    Next-destination recommender            73%   do riders' trips repeat enough to be predictable?
    Small Transformer on trip sequences     64%   will it train to anything useful on a laptop in a day?
    Effect of a price change on rides       61%   was there ever a price change, with data either side?
  chosen                                                 -> Dock-empty early warning
```

The scores are judgements, and you should argue with them. That's the
point of writing them down: you can argue with a 3, you can't argue
with "it seems more interesting". The weights are judgements too. If
you have six weeks rather than three sessions, "fits in three sessions"
matters less.

The last column matters more than the score. For every candidate, name
the **one question that would sink it**, and if you can, answer it
before committing. The price-change project is a lovely causal question
(phase 1), but if there was never a price change with data on both
sides, there's no project, however much you care. Ten minutes of
checking now beats two sessions of discovering it.

Candidates for your own capstone, one or two per phase, to get you
started:

- **Phase 1, causal and Bayesian:** did a change (a feature, a price,
  a policy) cause an effect, estimated two ways, with an honest
  interval; or a hierarchical model across many small groups.
- **Phase 2, time series, recommenders, graphs:** a forecaster that
  beats seasonal-naive on a real series; a recommender on implicit
  feedback; a link predictor on a network you know.
- **Phase 3, Transformers and RL:** a small Transformer on a sequence
  you care about (music, code, DNA, chess moves); an agent in an
  environment you build.
- **Phase 4, LLMs, agents, RAG:** a grounded assistant over documents
  you actually use, with an eval set you wrote yourself; a tool-using
  agent with a measured failure rate.
- **Phase 5, data at scale:** any of the above on data that genuinely
  needs chunks, streams or shards.

The best capstones usually combine two of these: a forecaster fed by a
stream, a recommender evaluated with a causal lens, a RAG system whose
retrieval is a ranking problem from phase 2.

## 2. Make it measurable

Once you've chosen, write the plan before you write any model code.
Every field below is decided **now**, before a single result exists:

```
    question:              At the start of each hour, which docks will run out of bikes during the hour after this one?
    unit:                  one dock-hour: a dock, at the top of an hour from 06:00 to 20:00
    lead time:             one hour: the van needs about that long to load up and get there
    decision it supports:  the rebalancing van can top up about 20 docks a day; send it where it matters
    primary metric:        Brier score (mean squared error of the predicted probability), lower is better
    operational metric:    recall at 20 alerts a day: of the dock-hours that ran empty, the share in the day's top 20
    baselines:             base rate; empty rate per dock and hour from training; logistic regression on four live features
    success:               Brier better than the best baseline, with the 95% bootstrap interval (by day) for the gain above 0
    test set:              the last 2 weeks, opened once, in part 2, after every choice is made
```

A few of these deserve a word.

- **The unit** is what one prediction is about. Get it wrong and
  everything downstream is muddled: "predict empty docks" could mean
  per dock per day, per dock per hour, or per minute.
- **The lead time** came out of the kill question in section 1. A
  prediction that a dock is empty *now* is useless; the van can't get
  there in time. Predicting the hour *after* this one is harder, and
  it's the version that's worth something.
- **Two metrics, one primary.** Brier score rewards honest
  probabilities (lesson 002 onwards), and it's the one success is
  judged on. Recall at 20 alerts a day is what operations will ask
  about. Pick the primary metric now, so you can't choose whichever
  looks better later.
- **The success rule** includes an interval. "Better than the
  baseline" by a margin smaller than the noise is not better (section 5
  measures how big that noise is).

This is **pre-registration**, the same idea as writing down an
experiment's analysis plan before you see the data (lesson 007). It
feels bureaucratic for a personal project. It's the single best
defence against fooling yourself, and you are the easiest person to
fool.

## 3. Gather or generate the data

The example generates ten weeks of dock-hours: 12 docks, 70 days,
predictions at the top of every hour from 06:00 to 20:00. Within each
hour, bikes leave and arrive in four 15-minute steps, and a dock "runs
empty" if it hits zero at any step. Each day has a shared mood (an
event, a holiday, a strike) that moves all the docks at once, and the
van resets every dock overnight. In week 7, a new office opens near
Westlands, and its weekday-morning demand jumps.

```
  dock-hours                                             -> 12,600 (12 docks x 70 days x 15 hours)
  rows in train | val | test                             -> 7,560 | 2,520 | 2,520
  dock-hours that ran empty, train | val                 -> 13.4% | 10.8%
  test set fingerprint (sealed)                          -> 2e90cab2c645
  emptiest dock in training                              -> Kenyatta Ave (21% of hours)
```

Three habits, whatever your data is:

**Split by time, and do it first.** Weeks 1 to 6 train, weeks 7 and 8
validate, weeks 9 and 10 test. The model will be used on the future,
so it's evaluated on the future (lesson 012, "holdouts that don't
cheat"). The test set is **sealed**: the script records its fingerprint
and never computes anything on it. You'll open it once, in part 2,
after every choice is made. Every time you look at a test score and
change something, the test set becomes a bit more of a training set.

**Write a data card.** `output/data_card.json` says where the data came
from, the unit, the label, the split, the test fingerprint, which
columns are known at prediction time and which **aren't**, and its
known quirks (including the Westlands office). It's a page of JSON and
it takes five minutes. In part 3, it's half of your write-up.

**If you generate data, know what you built in.** Simulated data is a
legitimate capstone choice (it's what every lesson in this track has
used), and it has one superpower: you know the truth. Its weakness is
that a model can only discover what you put in. Write down what the
simulator does, as the data card does, and don't claim the model found
something you planted.

If you're gathering real data, the same habits apply, plus one: save
the raw download untouched, with its date and source, before you clean
anything (lesson 045's manifest).

## 4. Check the data can't fool you

Two traps, both of which look like great results.

**A leaky feature.** The CSV has a column `bikes_at_end_of_hour`. It's
real data, and it's very predictive. It's also only known at :59, and
our prediction is made at :00:

```
  AUC with honest features (known at :00)                -> 0.942
  AUC adding bikes_at_end_of_hour (known at :59)         -> 0.974
```

The leak doesn't look absurd. It looks like a nice improvement, which
is exactly how leaks get into production. The defence is the data
card's list of what's known at prediction time, written before you
fit anything, and a rule that every feature is checked against it.

**A random split that hides a change.** Split weeks 1 to 8 by random
days instead of by time, and look at Westlands on weekday mornings,
where the new office changed everything in week 7:

```
  Westlands mornings, random days from weeks 1-8         -> predicted 30%, actual 38%
  Westlands mornings, by time: 1-6 train, 7-8 val        -> predicted 18%, actual 87%
```

With random days, the training set already contains some post-office
mornings, so the prediction looks roughly right and you'd conclude the
model handles Westlands fine. Split by time and the truth appears: the
model, trained on the old world, predicts 18% when the dock now runs
empty on 87% of weekday mornings. That's the failure you'll meet in
production, and a random split hides it from you until then.

Open `output/scoping.png`. The left panel shows Westlands jumping in
week 7, and the test weeks shaded but empty, because we don't look.

## 5. How much test data is enough?

Your test set has 14 days. How small an improvement can 14 days
actually detect? Measure it now, so you don't celebrate noise in part 2.

The script compares two of the baselines on validation (the dock-hour
table and the logistic regression) and bootstraps the difference in
Brier score. Dock-hours on the same day share weather, the day's mood
and the van, so they're not independent. Resample whole **days**, not
rows:

```
  Brier gain, logistic over the dock-hour table          -> +0.0369
  95% interval, resampling days                          -> [+0.0219, +0.0559]
  95% interval, resampling rows (too narrow)             -> [+0.0301, +0.0434]
```

Resampling rows pretends you have 2,520 independent observations. You
have 14 days, and within a day the rows move together, so the honest
interval is wider: here about two and a half times as wide. Using rows would make your
results look more certain than they are, every time.

Then the same bootstrap at different test-set sizes:

```
    days of test data   95% interval half-width (by day)
                    7                        0.0234
                   14                        0.0175
                   28                        0.0124
                   56                        0.0088
  smallest gain 14 test days can see, roughly            -> 0.0175 Brier (32% of the score)
```

The interval shrinks like one over the square root of the number of
days (the dotted line on the right of `scoping.png`), so halving it
takes four times the data. With 14 days, a model has to beat the
baseline by something like 0.0175 in Brier, about a third of the
score, before you can tell it apart from luck.

That's a sobering number, and it's a rough one: two models with very
similar errors give a less noisy difference than these two very
different baselines, so part 2 will measure it again for the actual
pair. But it tells you right now that a 2% improvement will be
invisible on this test set. If that's the size of gain you expect, the
choice is to get more test days, change to a less noisy metric, or
accept that part 2's answer may be "can't tell".

## 6. Baselines now

The last step of part 1 is the number part 2 has to beat, measured on
validation only:

```
    baseline                         Brier    AUC  recall @ 20/day
    base rate                       0.0973    0.5                -
    dock x hour table               0.0921  0.716            23.1%
    logistic, 4 honest features     0.0553  0.942            35.9%
    (perfect foresight)             0.0000  1.000            54.6%
  the number part 2 has to beat                          -> logistic, 4 honest features: Brier 0.0553
```

A few things to read off it. The dock-hour table, the "obvious" model,
barely beats the base rate, because when a dock runs empty depends far
more on how many bikes it has right now than on the clock. A logistic
regression on four live features (bikes now, the change over the last
hour, whether it ran empty last hour, rain) is already strong. So the
bar for part 2 is not low, which is far better to learn today than
after building something elaborate that loses to it.

The perfect-foresight row shows the ceiling for the operational metric:
on busy days more than 20 dock-hours run empty, so even a perfect model
catches only 54.6% with 20 alerts. The logistic catches 35.9%, about
two thirds of what's possible. That framing ("two thirds of the
achievable") is much more useful to operations than "35.9%".

Everything ends up in `output/plan.md`: the plan fields, the baseline
table, the target, the smallest detectable gain, the test fingerprint,
and two short sections that every plan needs: **out of scope** (no
live deployment, no van routing) and **risks** (demand changing faster
than the model, an alert budget that's a guess). Out of scope is the
section that saves the project. Write down what you won't do, and you
won't drift into doing it in session two.

## What to remember

- Choose with a **written rubric**, and name the **one question that
  would sink** each candidate. Answer it before you commit.
- Write the plan **before any model code**: the unit, the lead time, a
  primary metric, the baselines and a success rule with an interval.
- **Split by time, first**, and seal the test set with a fingerprint.
  Open it once.
- Write a **data card**: source, label, split, known quirks, and which
  columns are known at prediction time and which aren't.
- Check for **leaks** and for **random splits that hide change**; both
  look like good results.
- **Bootstrap by the unit that's independent** (here, days), and work
  out the smallest gain your test set can detect before you need it.
- Measure the **baselines today**. A strong simple baseline is the most
  useful thing you can learn in part 1.

## What to do now

1. Run `lesson.py`, then read `output/plan.md` and
   `output/data_card.json` alongside this page.
2. Do the exercises in [`exercises.md`](exercises.md). Exercise 4 is
   the real work: your own capstone plan.
3. Next: lesson 049, **Capstone, part 2: build and evaluate**. Build the
   pipeline, beat your baseline, open the test set once, and report the
   uncertainty and the failure cases honestly.
