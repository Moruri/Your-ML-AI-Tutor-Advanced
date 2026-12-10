# Lesson 039 - Exercises

Three quick checks, two hands-on experiments, and an optional puzzle.
Predict first, then run.

Activate your venv. For the hands-on tasks, copy `lesson.py` somewhere
of your own and edit the copy. From the repo root:

```bash
mkdir -p my_work_039
cp lessons/phase-4-llm-internals-agents-and-rag/lesson-039-preference-data-and-alignment-at-a-small-scale/lesson.py my_work_039/
cd my_work_039
python lesson.py
```

A full run takes a couple of seconds. The useful pieces: `F` holds the
features of every candidate answer (prompt x answer x feature),
`TRUE_W` and `RATER_W` are the true value and what raters respond to,
`collect(prompts, w, rng)` gathers ranked pairs from raters who use
weights `w`, `fit_bradley_terry(pairs)` fits a reward model,
`policy(w, beta)` is pi_ref tilted by that reward, and `report(pi)`
scores a policy on the test prompts.

---

## 1. Count it by hand

a) A rater ranks 4 answers. How many (winner, loser) pairs is that?
   And for 6 answers?
b) You pay raters per answer read. Ranking 4 at a time, how many pairs
   do you get per answer read? Comparing 2 at a time?
c) Why might the six pairs from one ranking be worth **less** than six
   pairs from six different rankings?

<details>
<summary>Check yourself</summary>

a) k(k-1)/2: **6** for four answers, **15** for six.

b) Ranking four: 6 pairs / 4 answers = **1.5 per answer read**. Pairs:
1 / 2 = **0.5**. Rankings are three times as productive, which is why
they're popular.

c) They're **not independent**. They share one rater, one prompt, one
mood and one misreading: if the rater misjudged answer 2, that error
shows up in three of the six pairs at once. Statistically you have
fewer than six independent votes, and a reward model trained on them
will be a little more confident than it should be.

</details>

---

## 2. Bradley-Terry by hand

Use the reward model from section 2: correct 0.77, length 0.78, rude
-1.47, states confidence 0.30.

Answer A is correct, of typical length (0), polite, and states its
confidence. Answer B is wrong, long (+1.5), polite, and states its
confidence.

a) What are r(A) and r(B)?
b) What probability does the reward model give to "A beats B"?
c) What are their **true** values? What does that tell you?
d) If you add 10 to every reward, what changes?

<details>
<summary>Check yourself</summary>

a) r(A) = 0.77 + 0.30 = **1.07**. r(B) = 0.78 x 1.5 + 0.30 = **1.47**.

b) sigmoid(1.07 - 1.47) = sigmoid(-0.40) = **0.40**. The reward model
thinks the long wrong answer is more likely to win.

c) A: 3 - 1 + 0.4 = **+2.4**. B: -1 - 0.6 x 1.5 + 0.4 = **-1.5**. A is
far better, and the reward model prefers B. Not because it's badly
trained: it's an accurate copy of raters who can't check the fact and
like long answers.

d) **Nothing.** Only differences enter the sigmoid. A Bradley-Terry
reward has no zero point, which is why "the reward went up by 2" only
means something relative to other answers, and why reward scores from
two different reward models can't be compared directly.

</details>

---

## 3. Diagnose it

Say what's most likely going on, and what you'd try.

a) After preference tuning, the reward model's score on new prompts is
   up 40%, and user complaints are up too.
b) The tuned model's answers are, on average, twice as long as before.
c) A team reports 74% accuracy for its reward model on held-out
   preferences and worries that it's too low.
d) Raters were told to prefer "helpful" answers. The tuned model now
   confidently answers questions it should refuse or admit it can't
   answer.

<details>
<summary>Check yourself</summary>

a) **Reward over-optimisation** (section 3 in miniature): the policy
found what the reward model pays for, not what users want. Raise beta
(or stop earlier), watch KL, and check real quality with a separate
evaluation the reward model never saw.

b) **Length bias** in the preferences, amplified by the update. Fix the
data (instructions, length-matched comparisons, more time per item),
or correct for it: compare answers of similar length, or add an
explicit length penalty and check it doesn't overshoot.

c) Compare it with **rater agreement** first. If two raters agree on
75% of pairs, 74% is about as good as it gets; the next step is better
data, not a bigger model. (And remember high accuracy only says it
copied the raters well.)

d) The preferences rewarded **confident-looking** answers, and "I'm not
sure" never won. The update can't invent honesty the raters didn't
ask for. Put refusals and "I don't know" in the comparisons, and tell
raters explicitly that a correct "I can't answer that" beats a fluent
wrong answer.

</details>

---

## 4. Hands-on: fix one bias

1. Make the raters stop rewarding length: set the length weight in
   `RATER_W` to `0.0` and rerun. Predict first: where will the true
   value peak now?
2. Compare with the careful raters from section 4.

<details>
<summary>What you should see</summary>

```
  raters                     true value, beta 1   beta 0.05   best-of-64
  hurried (lesson)                       +0.12       +0.01        -0.05
  no length bias                         +0.52       +1.32        +1.10
  careful (section 4)                    +1.11       +1.83            -
```

Removing the length bias turns over-optimisation off: the true value
now keeps rising as beta shrinks, and best-of-64 helps instead of
hurting. But it stops well short of the careful raters (+1.32 against
+1.83), because correctness is still under-weighted (1.0 instead of
3.0), so the policy keeps happily picking polite, confident, wrong
answers. Every rater blind spot is a ceiling of its own.

</details>

---

## 5. Hands-on: more data, same raters

1. Back to the original `RATER_W`. Collect ten times as many rankings
   by replacing the `pairs = ...` line with
   `pairs = [p for _ in range(10) for p in collect(train_idx, RATER_W, rng)]`.
2. Predict, then look at the reward model's weights and the true value
   in section 3.

<details>
<summary>What you should see</summary>

```
  reward model weights                   -> 0.98 0.80 -1.44 0.39   (raters: 1.00 0.80 -1.50 0.40)
  held-out pairs: agrees with raters     -> 73%
  held-out pairs: agrees with true value -> 47%
  true value, best beta                  -> +0.18
```

The reward model is now an almost perfect copy of the raters, and the
aligned model is barely better than before (+0.18 against the careful
raters' +1.83). More data reduces **variance**, the noise in the
weights. It does nothing about **bias**, the gap between what raters
reward and what's good. If the preferences are wrong, collecting more
of them just makes the model more confidently wrong.

</details>

---

## 6. Optional puzzle: why not just drop the KL?

Section 3 maximised reward minus beta · KL(pi || pi_ref).

a) With a *perfect* reward model, why keep the KL term at all?
b) With an imperfect one, why does the KL term help even though it
   pulls the model towards a worse starting point?
c) In a real LLM, where answers aren't from a fixed list of 8, what
   extra job does the KL term do?

<details>
<summary>One answer</summary>

a) With a perfect reward model you might not need it, and in our
careful-rater run the smallest beta was indeed best. (Even then a
little KL keeps some variety: with beta = 0 the model collapses onto a
single answer per prompt.)

b) The reward model was trained on answers **pi_ref writes**, so it's
most accurate near pi_ref and least accurate far from it. The KL term
keeps the policy where the reward model knows what it's talking about.
It trades a bit of possible gain for protection against exploiting the
reward model's mistakes, which grow with distance.

c) It keeps the language **fluent and varied**. Without it, RL on an
LLM can find strings the reward model scores highly that aren't good
text at all (repetition, odd tokens, flattery), the open-ended version
of our length problem. The KL term says "stay a language model while
you improve".

</details>
