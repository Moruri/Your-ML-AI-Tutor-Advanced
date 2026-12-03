# Lesson 029 - Exercises

Three quick checks, two hands-on experiments, and an optional puzzle.
Predict first, then run.

Activate your venv. For the hands-on tasks, copy `lesson.py` somewhere
of your own and edit the copy. From the repo root:

```bash
mkdir -p my_work_029
cp lessons/phase-3-transformers-and-reinforcement-learning/lesson-029-policy-gradients-and-reinforce/lesson.py my_work_029/
cd my_work_029
python lesson.py
```

A full run takes about fifteen seconds. Each call to `reinforce(...)`
is one training run, well under a second for 6,000 trips, so the
hands-on tasks just call it with different arguments. It returns
`(theta, log)`, and `log[-1, 1]` is the true V(start) at the end.

---

## 1. One REINFORCE step by hand

A two-action policy has theta = [0, ln 3], so pi = [0.25, 0.75]. The
agent takes action 0, and the return from that step is G = 4. The
baseline is b = 2 and lr = 0.5. Ignore gamma^t (this is step 0).

a) What is grad log pi(action 0), using onehot(a) - pi?
b) What is the new theta?
c) What is the new pi? Did the action taken become more likely?
d) What would have happened if G had been 1 instead?

<details>
<summary>Check yourself</summary>

a) onehot(0) - pi = [1, 0] - [0.25, 0.75] = **[0.75, -0.75]**.

b) theta += 0.5 x (4 - 2) x [0.75, -0.75] = [0.75, -0.75], so theta =
[0.75, ln 3 - 0.75] = **[0.75, 0.349]**.

c) pi = softmax([0.75, 0.349]) = **[0.599, 0.401]**. Yes: action 0
went from 25% to 60%, because it did better than the baseline. Notice
how much one step moved it. That's what lr 0.5 does with one sample.

d) G - b = -1, so the update is [-0.375, +0.375] and action 0 becomes
*less* likely. Same action, same state; only "better or worse than
usual" decides the direction.

</details>

## 2. When every return is negative

In the town, every trip's return is below zero for the random policy.
Without a baseline, consider the update for a single step.

a) Which way does it push the probability of the action that was
   taken? Does that depend on whether it was a good action?
b) Then how can REINFORCE without a baseline learn anything at all?
c) Why does that make it slow?

<details>
<summary>Check yourself</summary>

a) With G_t < 0, the update is a negative multiple of onehot(a) - pi,
so the action taken is **always pushed down** and the others up,
good action or bad.

b) Through the sizes. A good action is pushed down *a little* (its G_t
is only mildly negative), a bad one is pushed down *a lot*. Averaged
over many trips, the actions that are pushed down least end up gaining
probability, and the expectation is exactly the true gradient.

c) The useful signal is a small difference between large pushes, and
each trip only shows you one of them. That's the variance in section 2
(635 for reward-to-go against 28 with a baseline), and it's why the
no-baseline runs in section 3 wander and some get worse.

</details>

## 3. Why a baseline is free

The claim is that subtracting any b(s) that doesn't depend on the
action leaves the gradient's expectation unchanged.

a) Show that E_{a ~ pi(. | s)} [ b(s) grad log pi(a | s) ] = 0.
   (Hint: write the expectation as a sum and use pi grad log pi =
   grad pi.)
b) Would it still be unbiased if the baseline depended on the action,
   b(s, a)?
c) Section 2's constant baseline was the average return of the 3,000
   trips, computed from the same trips. Is that perfectly unbiased?

<details>
<summary>Check yourself</summary>

a) E[b(s) grad log pi(a | s)] = b(s) sum_a pi(a | s) grad log pi(a | s)
= b(s) sum_a grad pi(a | s) = b(s) grad (sum_a pi(a | s)) = b(s) grad 1
= **0**. Probabilities always sum to one, so their gradients sum to
zero.

b) No, in general. With b(s, a) you subtract b(s, a) grad log pi(a | s),
whose average is sum_a grad pi(a | s) b(s, a), which isn't zero unless
b is the same for every action. (Action-dependent baselines exist, but
they need a correction term.)

c) Very slightly not, because each trip's own return is part of the
average it's compared with. With 3,000 trips the effect is about 1 in
3,000, far below the noise. Section 3's learner avoids it entirely by
updating the baseline *after* using it.

</details>

## 4. Hands-on: the fading bonus without a baseline

Section 4 showed the fading entropy bonus rescuing REINFORCE *with* a
baseline. Does the bonus alone do the job?

**Predict:** with `baseline=False`, how many of five seeds escape the
drain in 6,000 trips?

```python
for sd in range(5):
    _, log = reinforce(episodes=6000, baseline=False, beta=3.0, beta_end=0.0, seed=sd)
    print(sd, round(log[-1, 1], 2))
```

<details>
<summary>Check yourself</summary>

You should see something like:

```
0 -13.1
1 -9.56
2 -10.21
3 -5.09
4 -10.14
```

**One** of five gets home; one ends worse than random. The bonus keeps
the policy uncertain, but without a baseline the gradient that should
steer it is mostly noise (section 2: cosine 0.12 for a 10-trip average),
so by the time the bonus fades it has mostly learned nothing, and it
falls into whatever is nearest. Exploration and variance reduction are
different tools; you need both.

</details>

## 5. Hands-on: dropping gamma^t

Most REINFORCE code you'll find doesn't include the gamma^t factor. In
your copy of `reinforce`, change

```python
        w = lr * GAMMA ** np.arange(len(r)) * adv
```

to

```python
        w = lr * adv
```

**Predict:** better or worse, after 1,000 and after 6,000 trips, with
the fading bonus? And is the new update still an unbiased estimate of
grad J?

```python
logs = np.array([reinforce(episodes=6000, beta=3.0, beta_end=0.0, seed=sd)[1] for sd in range(5)])
print("after 1,000:", logs[:, 19, 1].round(2), "after 6,000:", logs[:, -1, 1].round(2))
```

<details>
<summary>Check yourself</summary>

Something like:

```
after 1,000: [ -9.99 -11.34 -11.01  -9.53  -9.46]   (mean -10.27; was -11.35)
after 6,000: [-5.09 -5.08 -5.08 -5.07 -5.08]        (mean -5.08; was -5.12)
```

A little faster, and the same place in the end. It's **no longer an
unbiased estimate of grad J**: without gamma^t, a choice at step 20
counts as much as the first one, which is the gradient of a slightly
different objective (roughly, the average value of the states you
visit, not the value of the start). Here the two objectives agree on
the best policy, and the late steps learn faster with full-size
updates. In other problems they can disagree. It's a reasonable
shortcut as long as you know you're taking it.

</details>

## 6. Optional puzzle: when the best policy rolls a die

Q-learning acts with argmax, so its policy is always deterministic.
REINFORCE learns probabilities.

Imagine the rider's GPS breaks and it only sees which **column** it's
in, not the row. Cells (0, 3) and (2, 3) now look identical, and so
do (0, 0), (1, 0), (2, 0) and the start.

a) Can every deterministic policy still reach the depot from the
   start? Think about column 0.
b) Why might a policy that picks "up" with some probability and
   "right" with the rest beat every deterministic one?
c) What does that say about when policy-gradient methods have an
   edge?

<details>
<summary>Check yourself</summary>

a) In column 0 the rider must pick one action for all four cells. "Up"
from the start is fine but then it goes up again, and again, and
never turns right (except by skidding). "Right" from the start drives into the drain. A
deterministic policy has to choose between a rider stuck at the top
of column 0 for ever and one that hits the drain most of the time.

b) A rider that goes up with probability p and right with 1 - p
climbs for a step or two and then turns, often above the drain. It
can't do it reliably, but some randomness beats both bad certainties.
When states are **aliased** (look the same but aren't), the best
policy can genuinely be stochastic.

c) Policy gradients can represent and learn stochastic policies;
argmax-based methods can't. That matters with partial observations,
in games against opponents (where being predictable is exploitable),
and whenever the action is continuous and there's no argmax to take.

</details>
