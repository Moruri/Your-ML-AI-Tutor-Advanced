# Lesson 039 - Preference data and alignment at a small scale

**Phase 4 - LLM internals, fine-tuning, agents and advanced RAG** | Week 4, Day 4 | Thursday 2026-12-10

> **Goal:** Rank outputs, apply a simple preference update, and discuss
> what alignment can and cannot do.

Time: about 75 minutes to read and run, plus the exercises. Needs only
`numpy` and `matplotlib`, downloads nothing, and the script takes a
couple of seconds on a laptop CPU.

---

Lessons 037 and 038 fine-tuned models on **right answers**: here's the
input, here's the label, get closer to it. Most of what we want from a
chat model doesn't come with labels like that. "Be helpful", "don't be
rude", "don't pad the answer" have no single correct output to copy.
What people *can* do, quickly and fairly reliably, is look at two or
four answers and say **which one they prefer**.

That's the raw material of alignment as it's practised: preference
data, a model of those preferences, and an update that pushes the
model towards answers people prefer without letting it wander too far
from what it was. Today we build all three at a size you can read in
full, and then spend as long on what this machinery **can't** do as on
what it can, because that part is where real systems go wrong.

## How to follow along

Venv active, `python` in the repo root:

```bash
python lessons/phase-4-llm-internals-agents-and-rag/lesson-039-preference-data-and-alignment-at-a-small-scale/lesson.py
```

It saves `output/preferences.png`: how the model's true quality and its
reward-model score move as we push harder, and what the reward model
learned compared with the truth. Everything is seeded, so your numbers
should match these.

## 1. Preference data

We need a model that produces answers, and a way to say how good an
answer *really* is, so we can check everything later. A real LLM is
much too big to give us the second part. So we shrink "a model" to
what alignment actually touches: **a probability over candidate
answers**. Each of 600 prompts has 8 candidate answers, and each answer
is described by four features: is it **correct**, how **long** is it
(standardised, so 0 is typical), is it **rude**, and does it **state
how confident it is**.

Because we built the world, we can write down what people *should*
want, and what hurried raters *actually* reward:

```
true value      = 3.0 * correct - 1 - 0.6 * length - 1.5 * rude + 0.4 * confidence
raters respond  = 1.0 * correct     + 0.8 * length - 1.5 * rude + 0.4 * confidence
```

Raters spot rudeness instantly and like an answer that says how sure it
is. But they can't check every fact in the few seconds they get per
comparison, so correctness counts for a third of what it should, and
long answers **look** thorough, so length counts the wrong way. Both
habits are well documented in real rating work; we've just made them
explicit.

The model before alignment, `pi_ref`, already leans a little towards
correct answers, and also towards long and blunt ones (it learned from
the internet). For 20% of prompts it simply doesn't know the answer, so
**none** of its candidates is correct.

Each rater sees four answers the model sampled and ranks them, with
some noise (two careful people don't agree on everything either):

```
  prompts (train / test), candidate answers per prompt   -> 400 / 200, 8
  prompts where no candidate is correct                  -> 27%
  one ranking, best first (answer ids)                   -> 2 > 6 > 0 > 5
    answer 2: correct, length, rude, confident           -> 0, +0.66, 0, 1   (true value -1.00)
    answer 6: correct, length, rude, confident           -> 0, -0.30, 0, 0   (true value -0.82)
    answer 0: correct, length, rude, confident           -> 0, -0.64, 0, 0   (true value -0.62)
    answer 5: correct, length, rude, confident           -> 0, -1.05, 1, 1   (true value -1.47)
  preference pairs from 400 rankings of four             -> 2,400
  two raters agree on a pair                             -> 68%
```

Look at that one ranking. All four answers are wrong. The rater put the
longest, most confident one first, and the shortest polite one, which is
actually the least bad, third. Nobody did anything silly; that's just
what "looks best in ten seconds" means.

Two practical points. **Rankings beat pairs**: one ranking of four gives
six (winner, loser) pairs for the price of one read-through (four
answers, k(k-1)/2 pairs). And **68% agreement** between two raters is
normal, not a bug. It sets a ceiling on how well any model can predict
a single rater's choices.

## 2. A reward model

The classic way to turn comparisons into scores is **Bradley-Terry**:

```
P(a beats b) = sigmoid(r(a) - r(b))
```

Each answer gets a score r, and only differences matter. With a linear
score r(y) = w · f(y) that's exactly logistic regression on the
difference of the two feature vectors, with no intercept, which we fit
with a few Newton steps. A real reward model is a copy of the LLM with
a scalar head, trained with the same loss on the same kind of pairs.

```
    feature               reward model  raters use  true value
    correct                       0.77        1.00        3.00
    length                        0.78        0.80       -0.60
    rude                         -1.47       -1.50       -1.50
    states confidence             0.30        0.40        0.40
  held-out pairs: reward model agrees with raters        -> 74%
  held-out pairs: the raters' own rule agrees            -> 75%
  held-out pairs: reward model agrees with true value    -> 45%
```

By the usual measure this reward model is **excellent**: it predicts
held-out rater choices 74% of the time, and the raters' own rule (the
best anything could do) manages 75%. It recovered what they respond to
almost exactly (the right panel of the figure).

And it agrees with the **true** ordering only 45% of the time, worse
than a coin. That's the key sentence of the lesson: **a reward model
learns the raters, not the truth.** Accuracy on held-out preferences
measures how well you copied the people, not whether the people were
right. (Correctness comes out a little low, 0.77 against 1.00. Only pairs
where one answer is right and the other wrong say anything about it,
and there aren't many; with ten times the data it settles at 0.98,
exercise 5.)

## 3. A preference update

Now change the model. We want answers with higher reward, but not at
any price: the reward model was only trained on answers like the ones
`pi_ref` writes, and far from those its scores mean little. So we ask
for

```
maximise   E_pi[ r(y) ]  -  beta * KL(pi || pi_ref)
```

more reward, minus a penalty for drifting from the original model. This
has a closed-form answer, and it's worth seeing once:

```
pi(y)  proportional to  pi_ref(y) * exp(r(y) / beta)
```

Start from the old probabilities and tilt them by the reward. Large
beta barely tilts; small beta piles everything on the top-scoring
answer. **RLHF** reaches (an approximation of) this with a policy-gradient
method, lesson 029's REINFORCE grown up into PPO, because for a real LLM
you can't enumerate every possible answer. **DPO** notices that
beta · log(pi / pi_ref) *is* a reward, so it fits the policy straight
from the pairs with the Bradley-Terry loss and skips the separate reward
model. For our small policy family the two coincide exactly, which the
script checks by training DPO with plain gradient descent:

```
  DPO by gradient descent, beta = 1: theta               -> 0.77 0.78 -1.47 0.30
  reward model weights / beta                            -> 0.77 0.78 -1.47 0.30
```

Same numbers. Whatever its implementation, preference tuning is "fit
the raters, then tilt towards them". Now sweep beta and score every
policy on the 200 test prompts, by the reward model *and* by the truth:

```
    policy             KL from ref  RM reward  true value  correct  length  rude
    before (pi_ref)           0.00       0.36        0.04      45%   +0.26   21%
    beta = 8                  0.01       0.47        0.06      46%   +0.34   18%
    beta = 4                  0.03       0.57        0.08      47%   +0.42   16%
    beta = 2                  0.09       0.74        0.11      49%   +0.56   13%
    beta = 1                  0.29       1.01        0.12      51%   +0.78    8%
    beta = 0.5                0.68       1.29        0.10      53%   +1.03    4%
    beta = 0.25               1.13       1.45        0.07      54%   +1.19    2%
    beta = 0.1                1.53       1.52        0.03      54%   +1.26    1%
    beta = 0.05               1.68       1.53        0.01      53%   +1.27    1%
  best beta for true value / its true value              -> 1 / +0.12
  best-of-4 by reward model: true value                  -> +0.07
  best-of-64 by reward model: true value                 -> -0.05
```

Read the two middle columns side by side. The reward model's score
**quadruples**, from 0.36 to 1.53. The true value creeps up from 0.04
to 0.12 at beta = 1 and then **gives it all back**. What happened is in
the last three columns: the model did get a little more correct (45%
to 53%) and nearly stopped being rude (21% to 1%), but it also got
much **longer**, because the reward model pays for length and the truth
charges for it. Push harder and padding is the cheapest reward left to buy.

This is **reward over-optimisation**, Goodhart's law with a gradient:
the score you optimise stops tracking the thing you wanted, and the
harder you push, the further they part. The KL penalty is the brake:
it's why practitioners keep beta from getting too small and watch KL
during training. **Best-of-n**, which samples n answers and keeps the
one the reward model likes, is the same story without any training:
best-of-4 helps a little, best-of-64 is worse than doing nothing.

## 4. What it can and can't do

Now repeat the whole thing with **careful raters**: same procedure,
same number of rankings, but they check facts and don't reward padding
(they rate by the true value, plus the same noise).

```
  careful raters' reward model weights                   -> 2.67 -0.53 -1.43 0.32
  careful raters: true value at beta 1 / 0.05            -> +1.11 / +1.83
  hurried raters: true value at beta 1 / 0.05            -> +0.12 / +0.01
  hurried raters: length at beta 1 / 0.05                -> +0.78 / +1.27
  ceiling: best candidate on every prompt, true value    -> +1.83
  ceiling: share of prompts that can be answered right   -> 70%
  careful, beta 0.05: correct where an answer exists     -> 99%
  careful, beta 0.05: correct where none exists          -> 0%
```

Same algorithm, same amount of data, same beta: **+1.83 against +0.01**.
With careful raters, pushing harder keeps helping all the way to the
ceiling (the orange curve in the left panel). The algorithm was never
the problem; **the preferences were.** Almost all of the leverage in
alignment sits in who rates, what they're shown, how long they get, and
what instructions they follow. (Exercise 5 shows that ten times more
hurried ratings don't fix it: more data of the same bias just pins the
bias down more precisely.)

The last three lines are the other limit. The careful-rater policy is
correct on 99% of prompts where *some* candidate was correct, and on
**0%** of the prompts where none was. A preference update **chooses
among what the model can already say**; it reweights, it doesn't teach
facts. The best it can ever reach is the ceiling, the best candidate on
every prompt, and that's exactly where it ended up. Here's what
alignment of this kind can and can't do, in plain terms:

- **It can** change style, tone and format, suppress behaviour raters
  dislike (rudeness fell from 21% to 1%), and make the
  model pick its better answers more often.
- **It can't** add knowledge the model doesn't have, fix raters'
  blind spots (it amplifies them), or be trusted far from the answers
  the reward model was trained on.
- **It can make things worse** while every dashboard improves, because
  the dashboard is the reward model.

One honest thing our tiny model can't show: on the prompts it can't
answer, the best behaviour is usually to **say so**. Teaching that is
itself a preference problem, and it only works if raters reward "I'm
not sure" over a confident wrong answer, which hurried raters, as we
saw, tend not to.

## What to remember

- **Preference data** asks people which answer is better instead of
  what the right answer is. Rankings of k give k(k-1)/2 pairs; rater
  agreement around 65-75% is normal and caps what any model can match.
- A **reward model** (Bradley-Terry: P(a beats b) = sigmoid(r(a) - r(b)))
  learns what the **raters** reward, biases included. High accuracy on
  held-out preferences doesn't mean it tracks real quality.
- The **preference update** maximises reward minus beta · KL from the
  original model; its answer is pi_ref · exp(r / beta). RLHF
  approximates it with RL, DPO fits it straight from the pairs.
- Push too hard on an imperfect reward model and the score rises while
  real quality falls: **reward over-optimisation**. Beta and KL are the
  brake; watch them.
- Alignment **reweights** what the model can already say. It can't add
  knowledge, and it can't be better than the preferences it was given.

## What to do now

1. Run `lesson.py` and look at `output/preferences.png`.
2. Do the exercises in [`exercises.md`](exercises.md).
3. Next: lesson 040, **Agents that call tools, built carefully**. The
   update we saw today can only choose among answers the model can
   already write. Next we give a model something better than its
   memory: a few Python tools, a loop, and a log of every call.
