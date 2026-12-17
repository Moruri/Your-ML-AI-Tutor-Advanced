# Lesson 049 - Exercises

Two quick checks, two hands-on experiments, your own capstone, and an
optional puzzle. Exercise 4 is the one that matters: it's part 2 of
your capstone.

Activate your venv. For the hands-on tasks, copy the lesson's
`lesson.py` somewhere of your own and edit the copy. From the repo
root:

```bash
mkdir -p my_work_049
cp lessons/phase-5-large-scale-data-and-capstone/lesson-049-capstone-part-2-build-and-evaluate/lesson.py my_work_049/
cd my_work_049
python lesson.py
```

A full run takes under a second. The useful pieces: `A` is a dict of
numpy arrays, one per column; `TR`, `VA`, `TE` and `TV` are masks;
`CANDIDATES` maps names to feature lists; `featurise(mask, spec)`
builds features; `predict_model(name, mask)` scores a candidate
trained on weeks 1-6; `predict_final(name, mask)` scores a model
refitted on weeks 1-8; `boot_gain(p_old, p_new, mask)` returns the
Brier gain, its day-bootstrap interval and the bootstrap draws.

The hands-on exercises look at the **test** weeks in places. That's
fine here, because the test set has already been opened and the result
reported. Just don't use anything you find to change the chosen model
and report a new test score: that would be opening it twice.

---

## 1. Validation habits

Which of these are fine during part 2, and which quietly misuse the
data?

a) Trying twelve feature sets and keeping the one with the best
   validation Brier.
b) Noticing on validation that Westlands mornings are badly predicted,
   and adding a feature for them.
c) After seeing the test result, adding rain × bikes and reporting the
   new test score.
d) Refitting the chosen model on train + validation before the test.
e) Choosing the primary metric after seeing which one the new model
   wins on.
f) Reporting the test result together with the number of candidates
   you tried.

<details>
<summary>Check yourself</summary>

**Fine:** b, d and f. b is error analysis on validation, which is what
validation is for, as long as the idea is then judged on validation
like any other. d uses more, and more recent, data, as long as it's
decided beforehand and done for the baseline too. f is honest
reporting: a reader can judge how much selection happened.

**Not fine:** c turns the test set into a second validation set; the
new score is optimistic, and its interval is too narrow. e changes the
rules after the game; the primary metric was fixed in the plan.

**a is fine, with care.** Validation is for choosing. But the best of
twelve validation scores is a bit lucky, and the more candidates you
try, the luckier it gets. That's why the test set exists, and why f
matters.

</details>

---

## 2. Read the result

A teammate reads section 5 and writes in the draft report: "Our model
beat the baseline on the held-out test set (Brier 0.0558 vs 0.0577)."

a) What's wrong with that sentence?
b) Rewrite it in one or two sentences that a careful reader would
   trust.
c) The validation gain was +0.0035 with an interval above zero, and
   the test gain was +0.0019 with an interval that includes zero. Give
   two reasons the two can disagree without anything being wrong.

<details>
<summary>One answer</summary>

a) It leaves out the uncertainty. "Beat" claims a real difference, and
the interval [-0.0005, +0.0043] doesn't support that claim. It also
hides that the plan's success rule wasn't met.

b) "On the sealed test weeks, the new model scored 0.0558 against the
baseline's 0.0577, a gain of 0.0019 (about 3%). The 95% interval by
day, [-0.0005, +0.0043], includes zero, so the pre-registered success
rule was not met: the model looks better, but 14 days can't confirm
it."

c) First, the gain is small, and 14 days of either period carry noise;
a gain of 0.0035 on one fortnight and 0.0019 on the next is well
within what the intervals allow. Second, the models were refitted on
weeks 1-8 before the test, and the validation scores came from models
trained on weeks 1-6, so the two comparisons aren't of exactly the
same models. And the world keeps moving: the mix of days differs.

</details>

---

## 3. Hands-on: the window of the recent rate

The chosen model uses the Westlands-morning empty rate over the
previous **3** days. In your copy, add candidates with windows of 1, 2,
5 and 7 days to `CANDIDATES` (the feature names
`"west_am_recent_1"`, `"west_am_recent_2"` and so on already work),
and compare them on validation only. Before you run it, predict which
window reacts fastest to the change in week 7, and which is noisiest.

<details>
<summary>What you should see</summary>

Validation Brier, trained on weeks 1-6:

```
window (days)   1        2        3        5        7
val Brier       0.0536   0.0518   0.0518   0.0522   0.0523
```

One day reacts fastest but is very noisy: a single morning with three
dock-hours can only be 0%, 33%, 67% or 100%, and one odd morning swings
it. Two and three days tie, and longer windows lag the change more.
The lesson uses 3, which is a reasonable choice made before looking;
2 would have been just as defensible on validation.

Resist the urge to pick the window by test score. If you check, you'll
find the differences on the test weeks are tiny and noisy, which is
the point: with gains this small, tuning a window on the test set is
mostly tuning to noise.

</details>

---

## 4. Your capstone, part 2

In your own capstone folder:

a) **Pipeline.** Write one function that turns raw data into model
   inputs, and use it for every split. Check it reproduces your
   baseline from part 1.

b) **Candidates.** Try three to six ideas on validation only. Keep a
   log: the idea, the validation score, the paired interval for the
   gain over the baseline, and one line on why you tried it.

c) **Error analysis.** Find the slice where your baseline is worst.
   Let that guide at least one candidate.

d) **Choose and record.** Write the choice, the log and the success
   rule to a file before opening the test set.

e) **Open the test set once.** Apply your success rule exactly as
   written in your plan. Report the point estimate and the interval,
   whatever they say.

f) **Failure cases.** Report at least three slices and look at ten
   individual mistakes. Write one sentence on what each kind of
   mistake has in common.

<details>
<summary>A checklist before you call part 2 done</summary>

- [ ] The test fingerprint still matches the plan.
- [ ] Every feature is known at prediction time.
- [ ] The candidate log includes the ideas that didn't work.
- [ ] The choice was written down before the test set was opened.
- [ ] The test set was scored once, for the chosen model and the
      baseline.
- [ ] The result is reported with its interval, and compared with the
      success rule as written.
- [ ] Failure cases are described, not just counted.
- [ ] Any new ideas you had after seeing the test result are written
      in a "next time" list, not tried on the test set.

</details>

---

## 5. Optional puzzle: how many test days would settle it?

The test gain was +0.0019, with a 95% interval from -0.0005 to
+0.0043, from 14 days.

a) Roughly how wide is that interval, and what does its half-width
   say about the smallest gain 14 days can confirm here?
b) Intervals shrink like one over the square root of the number of
   days. Roughly how many test days would you need for an interval
   around a gain of 0.0019 to stay above zero?
c) What's the catch with waiting for more days?

<details>
<summary>One answer</summary>

a) The interval is about 0.0048 wide, so its half-width is about
0.0024. A gain has to be bigger than about 0.0024 before 14 days can
confirm it, and 0.0019 isn't.

b) To shrink the half-width from 0.0024 to below 0.0019 takes a factor
of about 1.26, and 1.26 squared is about 1.6, so about 1.6 × 14 ≈ 22
days, if the gain stays at 0.0019 and the day-to-day noise stays the
same. If the true gain is smaller than the observed one, it takes
longer.

c) More days means waiting, and waiting means the world can change
again. And you can't add the old test days to new ones and call it a
fresh test if you've already looked at them and changed the model.
The clean version is to freeze the model and score it on the *next*
few weeks as they arrive, which is what monitoring after shipping is
for (lesson 050).

</details>
