# Lesson 049 - Capstone, part 2: build and evaluate

**Phase 5 - Large-scale data and the advanced capstone** | Week 5, Day 3 | Thursday 2026-12-17

> **Goal:** Build the pipeline, beat a simple baseline, and report
> uncertainty and failure cases.

Time: about 80 minutes to read and run, then a session on your own
capstone. Needs only the standard library, `numpy` and `matplotlib`,
downloads nothing, and the script runs in under a second on a laptop
CPU.

---

In lesson 048 you chose a project, wrote down what success would mean,
and sealed a test set. Today is the part everyone looks forward to:
building the thing. It's also the part where projects most often fool
their owners. You try an idea, the score goes up a little, you try
another, and somewhere along the way the validation set becomes a
training set and the test set gets "just one quick look". By the end,
the number you report is the best of twenty attempts, and it won't
survive contact with new data.

So part 2 is as much about *how* you build as *what* you build. The
script continues the example capstone from lesson 048, the early
warning for Mji Bikes docks that are about to run out of bikes, and
works through it the way a careful project goes: one pipeline, a few
candidates judged on validation only, a choice written down before the
test set is opened, the test set opened once, and then an honest look
at where the model fails. The answer turns out to be more interesting
than a clean win, which is exactly why it's worth walking through.

If your own capstone is a different project, the steps are the same.
Only the models and the slices change.

## How to follow along

Venv active, `python` in the repo root:

```bash
python lessons/phase-5-large-scale-data-and-capstone/lesson-049-capstone-part-2-build-and-evaluate/lesson.py
```

The script regenerates lesson 048's data itself (the same `make_data`
with the same seed), so you don't need anything from lesson 048's
`output/` folder. It writes `output/validation_results.csv`,
`output/chosen.json` (the decision and the refitted models),
`output/test_results.json`, `output/failure_cases.csv` and
`output/evaluation.png`. Everything is seeded, so your numbers should
match these.

## 1. Reopen the plan, not the test set

Before building anything, check that you're still working on the
project you planned, with the data you sealed:

```
  rows in train | val | test                             -> 7,560 | 2,520 | 2,520
  test fingerprint now | in the plan                     -> 2e90cab2c645 | 2e90cab2c645
  fingerprint matches: same test set, still unopened     -> yes
  baseline: logistic, 4 honest features, val Brier       -> 0.0553
```

The fingerprint is the one from lesson 048's `plan.md`. If it didn't
match, something changed in the data or the split since the plan was
written, and every comparison with the plan's numbers would be
meaningless. It's a two-line check, and it's the kind of check that
saves a day when it fails.

The baseline to beat is the one the plan named: a logistic regression
on four live features (bikes now, the change over the last hour,
whether the dock ran empty last hour, rain), with validation Brier
0.0553. The success rule is the plan's too: on the test weeks, a lower
Brier score than the baseline, with the 95% bootstrap interval (by
day) for the gain above zero.

## 2. Build the pipeline

A pipeline is just the path from raw rows to a prediction. The one
rule that matters is that there is **one** path, used for training,
for validation, for the test set and later for shipping:

```python
def featurise(mask, spec):
    """spec is a list of feature names; the output always starts with a 1."""
```

Every candidate model is a short list of feature names, like
`["honest4", "dock"]`, and `featurise` builds the columns. Nothing
computes a feature by hand anywhere else. This sounds fussy for a
logistic regression, but the most common production bug in machine
learning is **training-serving skew**: a feature computed one way in
the notebook and slightly differently in the service. One function
makes that impossible.

One check that the pipeline is right: asked for the baseline's
features, it reproduces the baseline exactly.

```
  pipeline reproduces the baseline on validation         -> 0.0553
  features in 'baseline: logistic, 4 honest features'    -> 4
  features in '+ dock (one-hot)'                         -> 15
  features in '+ dock, curved bikes, hour, weekday'      -> 21
  features in '+ dock, Westlands-morning flag'           -> 16
  features in '+ dock, recent Westlands-morning rate'    -> 16
```

Every feature is on the data card's "known at prediction time" list,
or derived from labels of **earlier days**, which are known by the next
morning. The leaky `bikes_at_end_of_hour` from lesson 048 is never
touched.

## 3. Candidates on validation only

Now try a few ideas, all trained on weeks 1-6 and scored on weeks 7-8:

```
    candidate                                  Brier    AUC    gain vs baseline [95% by day]
    baseline: logistic, 4 honest features     0.0553  0.942                                -
    + dock (one-hot)                          0.0540  0.943       +0.0012 [+0.0003, +0.0021]
    + dock, curved bikes, hour, weekday       0.0540  0.944       +0.0013 [+0.0001, +0.0024]
    + dock, Westlands-morning flag            0.0529  0.947       +0.0024 [+0.0012, +0.0036]
    + dock, recent Westlands-morning rate     0.0518  0.949       +0.0035 [+0.0019, +0.0051]
```

Three things to read off this table.

**More features barely help.** Telling the model which dock it is
gains 0.0012. Adding curves in the bike count, the hour and the
weekday gains 0.0013, the same within noise. A gradient-boosted tree
and a small neural network (tried while preparing this lesson) did
*worse* than the baseline on validation. When a simple model already
has the feature that matters most (here, how many bikes are in the
dock right now), extra capacity mostly finds noise.

**Look at where the baseline fails.** Lesson 048's data card already
named a quirk: a new office opened near Westlands in week 7. Slice the
baseline's validation errors by it:

```
    validation slices of the baseline
    Westlands, weekday 07:00-09:00   rows    30  ran empty   87%  baseline predicts   40%  Brier 0.3593
    every other dock-hour            rows  2490  ran empty   10%  baseline predicts   11%  Brier 0.0516
  share of the baseline's validation Brier from Westlands mornings -> 7.7% (from 1.2% of rows)
```

Westlands on weekday mornings is 1.2% of the rows and 7.7% of the
baseline's error. The dock runs empty on 87% of those mornings, and the
baseline, trained on the old world, says 40%. **Error analysis beats
feature shopping**: the table of candidates told us nothing about
where to look, and one slice told us exactly.

**A flag isn't enough; recent history is better.** A fixed flag for
"Westlands, weekday morning" lets the model learn that those mornings
were bad *on average* in weeks 1-6, which they weren't. A **recent
rate**, the share of Westlands weekday-morning dock-hours that ran
empty over the previous three days, lets the model see what has been
happening *lately*. It gets the best validation score, 0.0518.

It isn't instant, though. The feature looks back three days, and those
days include the weekend, when the office isn't open:

```
    Westlands mornings, day by day in week 7 (recent 3-day rate the model sees)
    day 42 (Mon)   ran empty 100%   recent rate  67%
    day 43 (Tue)   ran empty 100%   recent rate 100%
    day 44 (Wed)   ran empty 100%   recent rate 100%
```

On the first morning after the change, the recent rate is still
diluted by the Friday before. Any feature built from recent history
lags a sudden change by about its window. That's a trade: a shorter
window reacts faster and is noisier.

Notice also how small these gains are: 0.0035 at best. In lesson 048,
the smallest gain 14 days could detect between two *very different*
baselines was about 0.0175. Here the intervals are much narrower,
around 0.001 to 0.002, because the models are similar and make most of
their mistakes on the same rows. When you compare two similar models,
the difference is far less noisy than either score, which is why the
bootstrap is always done on the **paired** difference, row by row (or
day by day).

## 4. Choose, and write it down before opening the test set

```
  chosen on validation                                   -> + dock, recent Westlands-morning rate
  refit on weeks 1-8                                     -> baseline and chosen model
  written                                                -> output/chosen.json
```

The choice is the lowest validation Brier. Both the chosen model and
the baseline are then **refitted on weeks 1-8**, so both get the same
extra data, including the most recent weeks. The decision, the
validation table, the refitted weights and the success rule are written
to `output/chosen.json` *before* anything touches the test weeks.
Section 5 reads the decision back from that file. It's a small ritual,
and it means the choice can't quietly change after the test result is
known.

Keep a log of everything you tried, including the ideas that failed.
Five candidates is fine. Fifty candidates chosen by validation score
means the winner's validation score is optimistic, and the test set is
the only honest check left.

## 5. Open the test set once

```
    model                                      Brier    AUC  recall @ 20/day
    baseline: logistic, 4 honest features     0.0577  0.929            48.8%
    + dock, recent Westlands-morning rate     0.0558  0.941            49.2%
    (perfect foresight)                       0.0000  1.000            73.1%
  test Brier gain over the baseline                      -> +0.0019
  95% interval, resampling days                          -> [-0.0005, +0.0043]
  bootstrap resamples where the gain is <= 0             -> 5.6%
  success rule met?                                      -> no
  gain as a share of the baseline's test Brier           -> 3.3%
```

The chosen model scores better on the test weeks: 0.0558 against
0.0577, a gain of 0.0019, and its AUC is higher too. But the 95%
interval for the gain runs from -0.0005 to +0.0043. It includes zero.
The plan's success rule asked for the interval to be above zero, so
**the success rule is not met**.

This is a real result, and it's worth sitting with rather than
explaining away. The right sentence for the write-up is: *"The new
model was better on the test weeks by 0.0019 in Brier (about 3%), but
with 14 test days we can't rule out that the difference is noise."*
Not "our model beats the baseline", and not "our model failed". The
evidence points one way, gently, and isn't conclusive.

The temptation now is to go back, try three more ideas, and open the
test set again. Don't. The moment you do, the test set is part of your
model selection, and the next interval you compute is too narrow.
Write down the result you got, and put the new ideas in part 3's list
of what you'd do next, to be tested on *new* data.

Why didn't the validation gain hold up? Partly because the gain was
always small, and partly because of where it came from, which is the
next section.

## 6. Failure cases

An average hides the places a model is used. Slice the test weeks:

```
    slice                             rows ran empty base pred  new pred base Brier new Brier
    Westlands, weekday 07:00-09:00      30       87%       40%       69%     0.5192    0.3266
    all other dock-hours              2490        9%       11%       11%     0.0522    0.0525
    bikes_now <= 2                     294       57%       64%       63%     0.2376    0.2414
    rain                               648        7%        8%        8%     0.0305    0.0309
    weekends                           720        6%        8%        8%     0.0353    0.0384
```

The new model does what it was built to do: on Westlands mornings it
predicts 69% where the baseline says 40%, and cuts that slice's Brier
from 0.5192 to 0.3266. Everywhere else it's a hair *worse*. Split the
overall gain into the two parts and the Westlands mornings contribute
+0.0023, while all the other dock-hours contribute -0.0004. The dock
one-hot columns, which helped a little on validation, cost a little on
the test weeks. That's normal: small validation gains from extra
features often don't survive.

Then look at individual mistakes, which `output/failure_cases.csv`
lists:

```
  ran empty, yet predicted under 20%                     -> 40 of 260 empties
    of those, at docks with 4+ bikes at :00              -> 40
  did not run empty, yet predicted over 80%              -> 11
```

- **Missed empties.** 40 dock-hours ran empty even though the model
  gave them less than 20%. Every one of them had 4 or more bikes at
  the top of the hour (the median was 7). These are docks that emptied
  *fast*, and nothing known at :00 said so: the surprise is in the
  next hour's demand, which the features can't see. A better model
  here needs better information (recent trip rates from nearby docks,
  events), not a cleverer fit.
- **False alarms.** All 11 confident false alarms were docks with
  **zero** bikes at :00. A dock that's empty now feels like a sure
  thing. But the prediction is for the *next* hour: in 7 of the 11,
  bikes arrived before the end of the current hour, and in the other
  4 the dock started the next hour empty but was refilled quickly. The
  lead time cuts both ways: it makes the prediction useful, and it
  makes "empty now" weaker evidence than it feels.

Finally, the operational metric, measured two ways. Lesson 048's
puzzle pointed out that "the top 20 of the day" needs to know the
whole day's scores. A dispatcher can't. An **online** rule can: fix a
probability threshold in advance, send the van whenever a dock-hour is
above it, at most 20 times a day, first come first served.

```
  threshold fixed on weeks 1-8 (about 20 alerts/day)     -> baseline 0.50, chosen 0.52
  recall, hindsight top 20 of the day: base | new        -> 48.8% | 49.2%
  recall, online threshold: base | new                   -> 43.5% | 43.5%
  alerts per day actually sent online: base | new        -> 13.0 | 12.5
```

With hindsight the new model catches a few more empties. With a rule a
dispatcher could follow, the two are equal at 43.5%, and both send
only about 13 alerts a day, because a threshold chosen on weeks 1-8
turned out to be too strict for weeks 9-10. The budget wasn't used up.
That's a useful thing to learn before anyone promises operations a
number: the hindsight metric flattered both models by about five
points, and the fixed threshold left a third of the budget unspent.

Open `output/evaluation.png`. The left panel shows calibration on the
test weeks: both models sit close to the diagonal, a little
overconfident at the top. The right panel shows each test day's Brier
for both models side by side, which is where you can see that the
gain comes from a handful of weekday mornings.

## What to remember

- Check the **test fingerprint** before you start, and keep the test
  set closed until every choice is made.
- Build **one pipeline** from rows to features, used everywhere, so
  training and prediction can't drift apart.
- Compare candidates on **validation only**, with paired, day-level
  bootstrap intervals. Similar models have much less noisy differences
  than their scores suggest.
- Do **error analysis**: slice the errors by what you know about the
  data. It tells you more than trying more features.
- **Write the choice down** before opening the test set, and open it
  **once**.
- Report the result the success rule gives you, even when it's "better,
  but not conclusively". Don't reopen the test set to improve it.
- Report **failure cases** by slice and by individual mistake, and
  measure operational metrics the way they'd really be used.

## What to do now

1. Run `lesson.py`, then read `output/chosen.json` and
   `output/failure_cases.csv` alongside this page.
2. Do the exercises in [`exercises.md`](exercises.md). Exercise 4 is
   the real work: building and evaluating your own capstone.
3. Next: lesson 050, **Capstone, part 3: ship, reflect and what you'd
   do next**. Package a minimal version, write it up, and leave a clear
   list of what you'd improve with more time.
