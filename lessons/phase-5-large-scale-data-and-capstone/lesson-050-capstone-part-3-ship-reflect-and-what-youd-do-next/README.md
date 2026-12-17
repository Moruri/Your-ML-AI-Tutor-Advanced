# Lesson 050 - Capstone, part 3: ship, reflect and what you'd do next

**Phase 5 - Large-scale data and the advanced capstone** | Week 5, Day 3 | Thursday 2026-12-17

> **Goal:** Package a minimal version, write it up, and leave a clear
> list of what you'd improve with more time.

Time: about 75 minutes to read and run, then a session to finish your
own capstone. Needs only the standard library, `numpy` and
`matplotlib`, downloads nothing, and the script runs in under a
second on a laptop CPU.

---

This is the last lesson of the track. In lesson 048 you chose and
scoped a project. In lesson 049 you built it, opened the test set once,
and got an honest answer that wasn't a clean win: the new model scored
better than the baseline, but not by enough for 14 test days to
confirm it. Today you finish. Finishing means three things, and none
of them is "make the number better".

**Ship** a minimal version: something small that someone else can run
and get the same answers you did. **Write it up**: a short report that
says what you asked, what you did, what you found, and where it falls
short. **Reflect**: what worked, what didn't, and what you'd do next,
in order, if you had more time.

A project that stops at "the model scores 0.0558" isn't finished. A
project that ends with a package, a report and a next-steps list is,
even when the result was "better, but not conclusively". Especially
then, in fact: knowing what you *don't* know yet, and what would settle
it, is most of what good judgement looks like.

The script finishes the example capstone from lessons 048 and 049, the
early warning for Mji Bikes docks that are about to run out of bikes.

## How to follow along

Venv active, `python` in the repo root:

```bash
python lessons/phase-5-large-scale-data-and-capstone/lesson-050-capstone-part-3-ship-reflect-and-what-youd-do-next/lesson.py
```

The script regenerates the same data as lessons 048 and 049 and refits
the same models on weeks 1-8, so it runs on its own. It writes a small
package into `output/ship/` (`model.json`, `predict.py`,
`example_input.csv`, `history.csv` and a `README.md`), plus
`output/report.md`, `output/next_steps.md` and
`output/shipping.png`. Everything is seeded, so your numbers should
match these; timings will differ.

## 1. Decide what to ship

Before packaging anything, decide *what* to package. Part 2 left you
with two models and a result that didn't meet the success rule:

```
  part 2 test Brier, baseline | chosen                   -> 0.0577 | 0.0558
  part 2 verdict                                         -> gain +0.0019, 95% by day [-0.0005, +0.0043]: not conclusive
  Westlands mornings, test Brier, baseline | chosen      -> 0.5192 | 0.3266
  decision                                               -> ship the chosen model, keep the baseline as a fallback
```

There isn't one right answer here, and it's worth arguing about. The
case for the **baseline**: it's simpler, it has four features instead
of sixteen, it doesn't need a history file, and nobody has shown it's
worse. The case for the **chosen model**: it was never worse than the
baseline beyond noise, it was better on the point estimate, and on the
one slice everyone already knew was a problem, Westlands on weekday
mornings, it cut the Brier score from 0.5192 to 0.3266. That's the
slice where the baseline would embarrass the project in front of
operations.

The script ships the chosen model, and keeps the baseline's weights
inside `model.json` as a fallback. The decision comes with a
condition: watch the Westlands slice after shipping, and if the new
model stops helping there, fall back. A shipping decision is allowed to
be provisional. It isn't allowed to be unexamined.

## 2. Package a minimal version

"Minimal" is the key word. A capstone doesn't need a web service, a
container or a dashboard. It needs the smallest thing that lets someone
else produce your predictions:

```
  output/ship/README.md                                  -> 1,006 bytes
  output/ship/example_input.csv                          -> 70,349 bytes
  output/ship/history.csv                                -> 374,748 bytes
  output/ship/model.json                                 -> 1,731 bytes
  output/ship/predict.py                                 -> 2,714 bytes
```

- `model.json` holds the model: feature names, weights, the list of
  known docks, the rule for the recent-rate feature, and the fallback
  baseline. A logistic regression *is* a list of numbers, so JSON is
  enough. It's readable, it works in any language, and unlike a pickle
  it can't execute code when loaded.
- `predict.py` reads the model, rebuilds the features and scores each
  row. It uses only the Python standard library, so whoever runs it
  doesn't need numpy, a venv or this course.
- `history.csv` holds earlier dock-hours **with** their outcomes. The
  recent-rate feature needs them: to know how often Westlands ran empty
  on recent weekday mornings, you need to know what happened on those
  mornings.
- `example_input.csv` is the test weeks without labels, so anyone can
  reproduce the reported score.
- `README.md` says how to run it and, just as important, its known
  limits.

The feature logic in `predict.py` is rewritten in plain Python, not
copied from the lesson's numpy code. That's a risk: two implementations
of the same feature can disagree. Which is why the next step exists.

## 3. Check the package

Run the package as a separate process, the way a user would, and
compare its answers with part 2's:

```
  rows scored by the package                             -> 2,520
  largest difference from part 2's predictions           -> 5.00e-07
  package Brier on the test weeks                        -> 0.0558
  time to start and score the test weeks                 -> 0.08 s
  bad input: rows scored                                 -> 1
    stderr: row 3: unknown dock: 'Kilimani North'; skipped
    stderr: row 4: bikes_now out of range: 35.0; skipped
  called without history.csv: exit code                  -> 2
  if it had guessed (recent rate = 0): test Brier        -> 0.0585
    on Westlands mornings, guessed | correct             -> 0.5510 | 0.3266
```

**Same answers.** The largest difference is 5 × 10⁻⁷, which is just the
rounding of the weights to ten decimals in JSON. The package's Brier
score on the test weeks is 0.0558, the same as part 2. This check is
the one that catches a feature computed differently in the package, the
training-serving skew from lesson 049.

**Bad input.** A file with one good row, one unknown dock ("Kilimani
North") and one impossible bike count (35, in a dock that holds 20)
gets the good row scored, and the two bad rows skipped with a message
that says which row and why. A package that crashes on the first bad
row is annoying; one that silently scores it is dangerous.

**Missing history.** Called without `history.csv`, the script stops
with exit code 2 and prints its usage. The first draft of this package
didn't: it treated missing history as a recent rate of zero and
carried on. That would have scored 0.0585 on the test weeks, *worse
than the baseline's 0.0577*, and 0.5510 on Westlands mornings instead
of 0.3266, with no warning at all. **Silent defaults are how shipped
models quietly get worse.** If an input is missing, refuse, or fall
back loudly.

## 4. Write it up

`output/report.md` is generated from the results, so the numbers in it
can't drift from the numbers the code produced. It's under thirty
lines:

```
**Result.** The shipped model scored 0.0019 better in Brier, with a 95%
interval by day of [-0.0005, +0.0043]. The pre-registered success rule was
**not met**: the improvement is plausible but not conclusive. Most of it comes
from Westlands weekday mornings (Brier 0.5192 to 0.3266).
```

A good capstone report answers six questions, in order, in a page or
two:

1. **What question, and for whom?** One or two sentences.
2. **What data, and how was it split?** Include how the test set was
   protected.
3. **What did you compare?** The baseline and the shipped model.
4. **What happened?** The numbers, with their uncertainty, and whether
   the success rule was met, as written.
5. **Where does it fail?** The slices and the kinds of mistakes.
6. **What are the limits?** What the result doesn't show.

The temptation is to leave out question 4's second half, the part
about the success rule. Resist it. A reader who finds out later that
the interval included zero will trust nothing else in the report. A
reader who is told up front will trust the rest.

## 5. After shipping: watch the model week by week

A model is evaluated once before it ships and continuously afterwards.
Replay the test weeks as if they had arrived one at a time after
shipping:

```
    week    rows   Brier  baseline mean pred ran empty  Westlands AM Brier
    9       1260  0.0520    0.0551     10.4%     10.1%              0.3354
    10      1260  0.0596    0.0604     12.1%     10.6%              0.3179
  model file fingerprint (sha256, first 12)              -> 4400f7decfd5
```

Each week, once the outcomes are known, you can compute the score the
model actually achieved, next to the baseline's, and the slice you
promised to watch. Two things stand out. The shipped model was ahead
of the baseline in both weeks, which is reassuring but still only two
weeks. And week 10 was harder for both models than week 9 (0.0596
against 0.0520), while the average prediction drifted above the actual
rate (12.1% against 10.6%). Week-to-week scores move around a lot, so a
monitoring chart needs several weeks before a rise means anything.

The fingerprint is there so you always know *which* model produced a
week's predictions. When a score changes, the first question is whether
the model changed or the world did.

Open `output/shipping.png`. The left panel shows Westlands weekday
mornings over the ten weeks, with the recent 3-day rate the model sees
following the jump in week 7. The right panel shows where the
difference between the two models lives: small overall, large on
Westlands mornings.

## 6. Reflect, and list what you'd do next

`output/next_steps.md` puts the next steps in order, each with a rough
value, a rough effort, and the evidence behind it:

```
    next step                                                  value   effort 
    Collect more weeks, and score the frozen model on them     high    low    
    Replace the fixed alert threshold with a daily budget rule high    medium 
    Add information about the next hour's demand               medium  high   
    Watch for changes like Westlands, at every dock            medium  medium 
    Try a bigger model                                         low     medium 
```

The order is the reflection. The most valuable next step isn't a new
model; it's **more data for the model you already have**. Lesson 049's
puzzle estimated that about 22 test days could settle a gain of this
size, and the next weeks of data will arrive anyway. Second is the
alert rule: in part 2, the fixed threshold sent only about 13 of the 20
daily alerts, so operations would be getting less than the budget they
offered. Only then come new features, aimed at the mistakes part 2
found: all 40 confident misses were docks with four or more bikes that
emptied fast. A bigger model is last, because part 2 already tried
extra features and boosted trees, and they didn't help on validation.

A reflection worth writing also covers what went well (the plan, the
sealed test set, the error analysis that found the Westlands problem)
and what you'd do differently (agree the alert budget with operations
in part 1; plan for more test days). Three short paragraphs is plenty.

## 7. The end of the track

```
  lessons in this track                                  -> 50, in five phases
  the last three                                         -> 048 scope, 049 build and evaluate, 050 ship and reflect
```

Fifty lessons ago this track started with uncertainty: what a
probability means, and how sure you can be. It went through causes and
experiments, time series, recommenders and graphs, Transformers written
from scratch, efficient training and reinforcement learning, and the
insides of language models, agents and retrieval. The capstone brought
those threads back to the habits that run underneath all of them:
write down what success means before you look, keep a baseline, protect
the test set, report uncertainty, look at the failures, and say plainly
what you don't know.

That's the point the curriculum set out at the start: not to collect
techniques, but to leave you able to ask better questions of data and
of models. From here, papers and documentation in any of these areas
are things you can read and teach yourself. Congratulations on getting
to the end.

## What to remember

- Decide **what to ship** deliberately, write down why, and keep a
  fallback if the decision is provisional.
- Package the **smallest thing** someone else can run: the model as
  plain data, one predict script, an example input, and a README with
  known limits.
- Check the package gives the **same predictions** as your evaluation,
  handles **bad input** clearly, and **refuses** missing inputs instead
  of guessing.
- Write a **short report**: question, data, comparison, result with
  uncertainty, failures, limits. Say whether the success rule was met.
- **Monitor** after shipping, week by week, against the baseline and on
  the slices you care about, and record which model version ran.
- Leave a **next-steps list in order**, with the evidence for each.
  Often the best next step is more data, not a bigger model.

## What to do now

1. Run `lesson.py`, then look inside `output/ship/` and read
   `output/report.md` and `output/next_steps.md`.
2. Do the exercises in [`exercises.md`](exercises.md). Exercise 4 is
   the last piece of your capstone: shipping and writing up your own
   project.
3. That's the track. If you want to keep going, pick the first item on
   your own next-steps list and treat it as a new, small project, with
   its own plan.
