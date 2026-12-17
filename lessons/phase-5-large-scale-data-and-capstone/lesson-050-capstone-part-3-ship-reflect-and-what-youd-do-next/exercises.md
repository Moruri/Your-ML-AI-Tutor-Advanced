# Lesson 050 - Exercises

Two quick checks, two hands-on experiments, the last part of your
capstone, and an optional puzzle.

Activate your venv. For the hands-on tasks, copy the lesson's
`lesson.py` somewhere of your own and edit the copy. From the repo
root:

```bash
mkdir -p my_work_050
cp lessons/phase-5-large-scale-data-and-capstone/lesson-050-capstone-part-3-ship-reflect-and-what-youd-do-next/lesson.py my_work_050/
cd my_work_050
python lesson.py
```

A full run takes under a second. The package ends up in
`output/ship/`. The useful pieces: `predict` is the shipped
`predict.py` imported as a module, `model_loaded` is
`model.json`, `W` holds the refitted weights, and `SHIP` is the
package folder.

---

## 1. What belongs in the package?

For each item, say whether it belongs in a minimal capstone package,
and why.

a) `model.json` with feature names and weights.
b) The training script.
c) A pickle of the fitted model object.
d) A README with how to run it and its known limits.
e) The raw training data.
f) A short note of the library versions used, if any are needed.

<details>
<summary>Check yourself</summary>

a) **Yes.** It's the model, in a form anyone can read.
b) **Useful, not essential** in the package itself; it belongs in the
project repository so the model can be rebuilt. The package only needs
to predict.
c) **Prefer not.** A pickle only loads in Python with compatible
library versions, and loading one can execute code. For a linear model
the weights are all you need. For a bigger model, use a format designed
for it (for example `safetensors` or ONNX) rather than pickle.
d) **Yes.** Without limits, users assume there are none.
e) **Usually not**, unless the features need it (as `history.csv`
does here). Raw data can be large or private.
f) **Yes**, if the package depends on libraries. This one doesn't,
which is part of why it's minimal.

</details>

---

## 2. Write the result honestly

Rewrite each sentence so that it reports the result without
overclaiming.

a) "The new model is significantly better than the baseline."
b) "The model predicts dock shortages with 94% accuracy." (AUC was
   0.941.)
c) "Our system will help the rebalancing van prevent empty docks."

<details>
<summary>One answer</summary>

a) "On the test weeks the new model had a lower Brier score (0.0558 vs
0.0577), but the 95% interval for the gain, [-0.0005, +0.0043],
includes zero, so the difference isn't conclusive."

b) AUC isn't accuracy. "The model ranked dock-hours by risk with an AUC
of 0.941 on the test weeks." If you want accuracy, choose a threshold
and report accuracy, precision and recall at it, or report the Brier
score for the probabilities.

c) "The model ranks docks by the chance they run empty in the next
hour. Whether that helps the van depends on acting on the ranking,
which this project didn't test." A prediction isn't an intervention;
showing that acting on it helps would be a causal question (phase 1).

</details>

---

## 3. Hands-on: a stale history file

In real use, `history.csv` has to be updated as outcomes arrive. In
your copy, make a stale version of `history.csv` that only contains
days before day 56 (the start of the test weeks), run the package with
it on `example_input.csv`, and compare the Brier score with the
correct one. Before running, predict which rows will be affected.

```bash
python -c "import csv; r=list(csv.DictReader(open('output/ship/history.csv'))); w=csv.DictWriter(open('output/ship/stale_history.csv','w',newline=''), r[0].keys()); w.writeheader(); w.writerows([x for x in r if int(x['day'])<56])"
cd output/ship && python predict.py model.json example_input.csv stale_history.csv > stale_predictions.csv
```

<details>
<summary>What you should see</summary>

```
history                          test Brier   Westlands mornings Brier
full, up to date                     0.0558                     0.3266
stale, nothing from day 56 on        0.0585                     0.5565
baseline (for comparison)            0.0577                          -
```

Only Westlands weekday-morning rows after the first test day are
affected: on day 56 the recent rate comes from days before 56, which
the stale file still has, but from day 57 on the recent rate is
missing and becomes zero. The overall score drops to 0.0585, *worse*
than the baseline's 0.0577, so the advantage the new model was shipped
for is gone and then some. Nothing crashed and no warning appeared.

That's the lesson: a package check on the day of shipping isn't
enough. Monitor the **inputs** too, for example by checking that
`history.csv` contains yesterday's outcomes before scoring today.

</details>

---

## 4. Your capstone, part 3

Finish your own capstone:

a) **Decide what to ship**, and write two or three sentences on why,
   including what you'd fall back to.

b) **Package** it: the model saved in a readable or standard format, a
   predict script or function, an example input, and a README with how
   to run it and its known limits.

c) **Check** the package: same predictions as your part 2 evaluation,
   at least two kinds of bad input, and any optional input missing.

d) **Write the report**, answering the six questions from section 4,
   in one or two pages.

e) **Reflect and plan**: what went well, what you'd do differently,
   and a next-steps list in order, each with its evidence.

<details>
<summary>A checklist before you call the capstone done</summary>

- [ ] Someone else could run your package from the README alone and get
      your reported score.
- [ ] The package's predictions match your evaluation.
- [ ] Missing or bad inputs produce a clear error, not a silent guess.
- [ ] The report says whether the success rule was met, as written.
- [ ] The report includes uncertainty and failure cases.
- [ ] The limits section says what the result doesn't show.
- [ ] The next-steps list is ordered, and the first item is something
      you could start tomorrow.
- [ ] You could explain the whole project, including its weak points,
      in five minutes.

</details>

---

## 5. Optional puzzle: the fallback that never fires

The shipped `model.json` keeps the baseline's weights as a fallback,
but nothing in `predict.py` ever uses them.

a) When should a fallback be used?
b) Why is an unused fallback still worth keeping in the package?
c) Sketch a rule that switches to the fallback automatically, and one
   way that rule could go wrong.

<details>
<summary>One answer</summary>

a) When the shipped model can't be trusted for this input or this
period: a required input is missing or stale (exercise 3), the input is
far outside what the model saw in training, or monitoring shows the
model doing worse than the baseline for a sustained period.

b) It records the decision from section 1: the baseline is the thing
you'd go back to, and its exact weights are versioned with the model.
It also makes switching cheap when the time comes.

c) One rule: if the shipped model's Brier score over the last two weeks
is worse than the baseline's, switch to the baseline and alert a
person. It can go wrong because two weeks is noisy (section 5 showed
weekly scores moving from 0.0520 to 0.0596), so it may switch on noise,
and switching changes the predictions, which changes what gets
monitored next. Any automatic switch needs a margin, enough data, and
a person told about it.

</details>
