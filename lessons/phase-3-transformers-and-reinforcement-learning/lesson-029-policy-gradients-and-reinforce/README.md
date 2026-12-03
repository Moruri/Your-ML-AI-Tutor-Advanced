# Lesson 029 - Policy gradients and REINFORCE

**Phase 3 - Transformers, efficient training and reinforcement learning** | Week 3, Day 5 | Thursday 2026-12-03

> **Goal:** Train a tiny policy with REINFORCE and see why variance is
> the enemy.

Time: about 90 minutes to read and run, plus the exercises. Needs only
`numpy` and `matplotlib`; the script takes about fifteen seconds on a
laptop CPU.

---

Lesson 028 learned a value for every (state, action) pair and then
acted greedily on it. The policy was an afterthought: whatever argmax
said. Today we turn that round. The rider gets a **policy with knobs**,
a probability for each action in each cell, and we turn the knobs
directly in whatever direction makes the expected return go up. No Q
table, no max, no bootstrapping.

This is the family of methods behind most modern RL, including the
fine-tuning of language models you'll meet in phase 4, so it's worth
getting the foundations exactly right. There's one idea, the **policy
gradient theorem**, which tells you how to estimate "which way is
uphill" from nothing but trips. There's one algorithm, **REINFORCE**,
that uses it. And there's one enemy, **variance**: a single trip says
very little about which of its choices were good. Most of this lesson
is about that enemy, plus one surprise about where honest gradient
ascent can lead.

## How to follow along

Venv active, `python` in the repo root:

```bash
python lessons/phase-3-transformers-and-reinforcement-learning/lesson-029-policy-gradients-and-reinforce/lesson.py
```

It saves `output/reinforce.png`: how noisy each gradient estimate is,
REINFORCE's learning curves with and without an entropy bonus, and how
fast the policy becomes certain at different step sizes. Everything is
seeded, so your numbers should match these closely.

## 1. The policy gradient theorem, plainly

Start with no states at all: a slot machine with three arms paying on
average r = [1, 2, 1.5], plus noise. The policy is a **softmax** over
three knobs theta:

```
  pi(a) = exp(theta_a) / sum_b exp(theta_b)
  J(theta) = sum_a pi(a) r(a)          the expected payout
```

We want the gradient of J. Differentiating directly is easy here,
because we know r. But an agent doesn't know r; it can only pull arms
and see payouts. The trick is one line of calculus. Since
d/dtheta log pi = (d/dtheta pi) / pi,

```
  grad J = sum_a grad pi(a) r(a)
         = sum_a pi(a) [grad log pi(a)] r(a)
         = E_{a ~ pi} [ r x grad log pi(a) ]
```

The last line is an **average over the agent's own experience**: pull
an arm from your current policy, multiply the payout by grad log pi of
the arm you pulled, and average. No knowledge of r is needed. For a
softmax, grad log pi(a) is refreshingly simple: **onehot(a) - pi**, so
"push up the arm you pulled, push down the others in proportion to how
likely they were", scaled by how good the payout was.

```
  J(theta) = expected payout at theta = 0              -> 1.500
  exact gradient pi(a) (r(a) - J)                      -> [-0.167  0.167  0.   ]
  finite-difference check                              -> [-0.167  0.167  0.   ]
  estimate mean(r x grad log pi),     10 pulls         -> [ 0.104  0.155 -0.259]
  estimate mean(r x grad log pi),    100 pulls         -> [-0.046  0.111 -0.065]
  estimate mean(r x grad log pi), 10,000 pulls         -> [-0.167  0.17  -0.003]
```

The estimator is **unbiased**: with 10,000 pulls it matches the exact
gradient. With 10 pulls it says the first arm should go *up*, which is
wrong. Hold on to that; it's the whole lesson in miniature.

The same trick works for a whole trip. The probability of a trajectory
is a product of policy terms and environment terms; take the log, and
the environment terms (the skids, which we don't know) don't depend on
theta, so they drop out of the gradient. What's left is the
**policy gradient theorem**:

```
  grad J = E [ sum_t  gamma^t  G_t  grad log pi(a_t | s_t) ]
```

where G_t is the discounted **reward-to-go** from step t, lesson 027's
return started at t. Read it as: for every choice in the trip, nudge
its probability up in proportion to what happened *after* it. The
gamma^t is there because our objective is the discounted return from
the start, so late choices count for less. (Many implementations drop
it; that's a small, deliberate bias, and exercise 5 asks what it
changes.)

## 2. The same gradient on the town, and how noisy it is

Back to lessons 027-028's town: slip 0.2, gamma 0.95, -1 a move, +10
at the depot, -10 in a drain. The policy has a table theta[s, a], one
softmax per cell. At theta = 0 it's the uniform random rider.

Because the town is small, we can compute the **exact** gradient with
the model. For a tabular softmax the theorem works out to

```
  dJ / dtheta[s, a] = d(s) pi(a | s) (Q(s, a) - V(s))
```

where d(s) is how often (discounted) the policy visits s, and
Q(s, a) - V(s) is how much better than average action a is there.
That's our answer key, the role Q* played yesterday:

```
  J = V(start) of the random policy                    -> -12.482
  |exact gradient|                                     -> 1.464
  biggest component                                    -> (3, 0) right: +1.061
```

Remember that last line. It's going to matter.

Now 3,000 random trips, and four ways to turn each one into a gradient
estimate. All four are unbiased (exercise 3 asks you to check why
subtracting a baseline doesn't add bias). They differ only in noise:

```
  whole return G_0 on every step                       -> variance  2373.3 | cos(mean, truth) 0.832 | cos, 10 trips 0.03
  reward-to-go G_t                                     -> variance   635.4 | cos(mean, truth) 0.943 | cos, 10 trips 0.12
  reward-to-go minus average return                    -> variance    40.2 | cos(mean, truth) 0.995 | cos, 10 trips 0.66
  reward-to-go minus V(s_t)                            -> variance    28.4 | cos(mean, truth) 0.997 | cos, 10 trips 0.70
  variance ratio, whole return vs V(s_t) baseline      -> 83.6x
```

"Variance" is the total variance of a one-trip estimate across all 64
knobs. "cos(mean, truth)" compares the average of all 3,000 estimates
with the exact gradient (1 is a perfect match in direction). "cos, 10
trips" is the typical match for an average of just 10 trips, which is
closer to what a learner actually uses per step.

- **Whole return.** Credit every choice with the whole trip's return.
  Unbiased, but a choice at step 20 gets blamed for the moves at steps
  1 to 19, which it couldn't have affected. With 10 trips the estimate
  points essentially at random: cosine 0.03.
- **Reward-to-go.** Credit each choice only with what came after it.
  Causality for free, and the variance drops almost 4x.
- **Minus a baseline.** Every return in this town is negative, so every
  action taken gets pushed *down*, and the gradient only comes out
  right as the small difference between big pushes. Subtract the
  average return and the signal becomes "better or worse than usual?".
  Variance falls by another 16x.
- **Minus V(s_t).** The best simple baseline is the value of the state
  you were in, so the weight is roughly "how much better than expected
  did this go from here?". 84x less variance than the first version,
  and a 10-trip average now points the right way (cosine 0.70).

Same expectation, two orders of magnitude difference in noise. That's
why variance is the enemy: with noisy gradients you need a tiny step
size and a huge number of trips, and RL trips are the expensive part.

## 3. REINFORCE, and an honest trip into the drain

**REINFORCE** is the theorem turned into a loop: drive one trip with
the current policy, compute G_t for each step, and update

```
  theta[s_t] += lr x gamma^t x (G_t - b(s_t)) x (onehot(a_t) - pi(. | s_t))
```

The baseline b(s) is learned on the fly, a running average of the
returns seen from each state. Five seeds each, 3,000 trips, lr 0.1:

```
  no baseline, after   250 trips                       -> V(start) mean -11.78 | worst seed -13.68
  no baseline, after 1,000 trips                       -> V(start) mean -11.85 | worst seed -14.61
  no baseline, after 3,000 trips                       -> V(start) mean -11.55 | worst seed -13.40
  with baseline, after   250 trips                     -> V(start) mean -10.53 | worst seed -11.04
  with baseline, after 1,000 trips                     -> V(start) mean -10.36 | worst seed -10.90
  with baseline, after 3,000 trips                     -> V(start) mean -10.20 | worst seed -10.22
  for reference: V*(start) / random policy             -> -4.90 / -12.48
```

Without a baseline, 3,000 trips barely move it from random, and some
seeds get *worse* along the way (-14.6). The baseline makes learning
smooth and consistent: every seed ends at -10.2. And -10.2 is
terrible. What did it learn?

```
  seed 0, with baseline: most likely actions           -> vv>^^<  v##^#^  vv>^>^  >HHHHG
  seed 0, with baseline: P(right) at the start         -> 0.998
  value of driving straight into the drain             -> -10.19
```

**It learned to drive into the drain.** From the start, "right" goes
straight into the first drain, which costs -10 and ends the trip.
Wandering at random costs -12.5 on average. So from where the policy
started, the drain really is an improvement, and section 2's exact
gradient said so: its biggest component was **(3, 0) right, +1.061**.
Gradient ascent did its job perfectly. It followed the slope uphill to
the nearest hill, which is a low one.

And once P(right) at the start is 0.998, the rider almost never sees
the rest of town, so the rest of the policy never gets any gradient to
learn from (that's why the arrows elsewhere are nonsense). The policy
has become certain before it became good. That's called **premature
convergence**, and it's the second enemy of policy gradients, after
variance.

## 4. Staying curious: an entropy bonus

The fix is to pay the policy a little for staying uncertain. Add
beta x H(pi(. | s)), the **entropy** of each visited cell's action
choice, to the objective. Entropy is highest (log 4 = 1.39) for a
uniform choice and 0 for a certain one, so the bonus resists
collapsing early. We can fade it out over training so the final policy
is free to be decisive. Same baseline, 6,000 trips, 5 seeds:

```
  no bonus, after 1,000 trips                          -> V(start) mean -10.36 | worst seed -10.90
  no bonus, after 6,000 trips                          -> V(start) mean -10.09 | worst seed -10.20
  constant bonus 1, after 1,000 trips                  -> V(start) mean -10.66 | worst seed -11.16
  constant bonus 1, after 6,000 trips                  -> V(start) mean  -6.78 | worst seed  -7.90
  bonus 3, fading to 0, after 1,000 trips              -> V(start) mean -11.35 | worst seed -11.63
  bonus 3, fading to 0, after 6,000 trips              -> V(start) mean  -5.12 | worst seed  -5.20
  seed 0, fading bonus: most likely actions            -> >>vv>>  v##v#v  >>>>>v  ^HHHHG
  for reference: V*(start) / drain route / top route   -> -4.90 / -5.05 / -5.51
```

Twice the trips alone doesn't help: without a bonus it's still in the
drain. A constant bonus gets out, but keeps the policy too random to be
great (-6.8). The fading bonus gets **every seed within 0.3 of
optimal**, and its most likely actions match the optimal policy along
the route the rider actually drives: up from the start, then right
along row 2 to the depot. (A few cells up top differ; it hardly ever
goes there, so it never had a reason to learn them.) Notice the price: after 1,000 trips the fading bonus
looks *worse* than no bonus. Exploring costs reward now to earn more
later, and if you stopped early you'd pick the wrong method.

## 5. Step size

With the fading bonus, three step sizes:

```
  lr 0.02                                              -> V(start) mean  -6.49 | worst seed -10.28 | entropy 0.82
  lr 0.1                                               -> V(start) mean  -5.12 | worst seed  -5.20 | entropy 0.48
  lr 0.5                                               -> V(start) mean -10.04 | worst seed -13.23 | entropy 0.25
  entropy of a uniform choice of 4 actions             -> 1.39
```

Too small and it's still learning when the trips run out (one seed
hasn't left the drain). Too big and a few noisy trips slam the policy
into certainty (entropy 0.25) before the bonus can help, and it ends up
worse than the drain. The right panel of the figure shows this: the
bigger the step, the faster entropy falls.

This is variance again, in another form. Each update is an unbiased
but noisy guess, and a big step takes the noise at face value. Lesson
028's alpha = 1 bug was the same failure for Q-learning. In policy
gradients it's worse, because the data you collect next depends on the
policy you just changed: one bad step changes what you see, and you may
never see the evidence that would undo it. Methods like PPO, which
you'll meet in phase 4, are mostly elaborate ways of saying "don't
change the policy too much in one step".

## What to remember

- A **policy gradient** method adjusts the policy's parameters directly
  to increase expected return. No value table is needed to act.
- **The theorem**: grad J = E[sum_t gamma^t G_t grad log pi(a_t | s_t)].
  The environment's unknown dynamics drop out, so it can be estimated
  from trips alone. For a softmax, grad log pi = onehot(a) - pi.
- **REINFORCE** is that estimate, one trip at a time. It's unbiased and
  very noisy.
- Cut variance without adding bias: use **reward-to-go**, and subtract
  a **baseline**, ideally V(s). Here that's 84x less variance.
- Gradient ascent finds a **local** optimum. A policy can become certain
  before it's good; an **entropy bonus** (faded over training) keeps it
  exploring.
- **Step size** matters more than in supervised learning, because the
  policy decides what data you'll see next.

## What to do now

1. Run `lesson.py` and look at `output/reinforce.png`.
2. Do the exercises in [`exercises.md`](exercises.md).
3. Next: lesson 030, **Actor-critic, reward design and failure modes**,
   replaces the slow, whole-trip baseline with a learned critic that
   judges every step, then hands an agent a badly specified reward and
   watches it find the loophole.
