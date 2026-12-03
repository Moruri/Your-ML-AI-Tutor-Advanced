# Lesson 030 - Actor-critic, reward design and failure modes

**Phase 3 - Transformers, efficient training and reinforcement learning** | Week 3, Day 5 | Thursday 2026-12-03

> **Goal:** Add a baseline or a critic, watch an agent game a badly
> specified reward, and name problems that should not be framed as RL
> at all.

Time: about 90 minutes to read and run, plus the exercises. Needs only
`numpy` and `matplotlib`; the script takes about twenty-five seconds
on a laptop CPU.

---

Lesson 029's REINFORCE judged every choice by what happened for the
rest of the trip. That's honest but slow: it has to wait for the end,
and the verdict is full of skids that had nothing to do with the
choice. Today the rider gets a second voice, a **critic**: a learned
V(s) that judges each step the moment it happens, using lesson 028's
TD error. Policy plus critic is **actor-critic**, and nearly every
policy-gradient method used in practice, including the PPO you'll meet
in phase 4, is a version of it.

Then we turn from the learner to the thing it learns from. An RL agent
optimises the reward you wrote, not the one you meant. We'll write a
well-meant bonus with a small loophole, train harder, and watch
deliveries go from 52% to 2% while the reward the agent is chasing
goes *up*. Then we'll fix the bonus properly, build a dashboard that
would have caught the problem without an answer key, and finish with
the most useful RL skill of all: recognising when not to use it.

## How to follow along

Venv active, `python` in the repo root:

```bash
python lessons/phase-3-transformers-and-reinforcement-learning/lesson-030-actor-critic-reward-design-and-failure-modes/lesson.py
```

It saves `output/actor_critic.png`: actor-critic against REINFORCE,
deliveries under the loophole reward as training goes on, and learning
curves with potential-based shaping. Everything is seeded, so your
numbers should match these closely.

## 1. Actor-critic: a verdict for every step

Same town as lessons 027-029: slip 0.2, gamma 0.95, -1 a move, +10 at
the depot, -10 in a drain. Two tables now. The **actor** is lesson
029's softmax policy theta[s, a]. The **critic** is a value estimate
V(s). After every single move:

```
  delta = r + gamma V(s') - V(s)            (just r - V(s) if s' is the end)
  critic:  V(s)     += lr_critic x delta
  actor:   theta[s] += lr x gamma^t x delta x (onehot(a) - pi(. | s))
```

delta is the TD error from lesson 028, now playing the role of
lesson 029's G_t - b(s): "did this step go better or worse than the
critic expected?". If V were exactly right, delta would be an unbiased
estimate of the **advantage** A(s, a) = Q(s, a) - V(s), the amount by
which action a beats the policy's average in s. REINFORCE keeps
lesson 029's learned baseline, both get an entropy bonus of 1 fading
to 0, and each runs five seeds of 2,000 trips:

```
  REINFORCE + baseline, after 500 trips                -> V(start) mean -10.61 | worst seed -11.00
  REINFORCE + baseline, after 1,000 trips              -> V(start) mean  -9.46 | worst seed -10.72
  REINFORCE + baseline, after 2,000 trips              -> V(start) mean  -9.21 | worst seed -10.24
  REINFORCE + baseline: trips to get within 0.5 of V*  -> 1,100, never, never, never, never
  actor-critic, after 500 trips                        -> V(start) mean  -9.74 | worst seed -10.29
  actor-critic, after 1,000 trips                      -> V(start) mean  -5.83 | worst seed  -5.91
  actor-critic, after 2,000 trips                      -> V(start) mean  -5.16 | worst seed  -5.19
  actor-critic: trips to get within 0.5 of V*          -> 1,550, 1,450, 1,550, 1,500, 1,550
  for reference: V*(start)                             -> -4.90
```

With this small bonus, four of five REINFORCE seeds are still stuck in
lesson 029's drain. Every actor-critic seed gets out, and they all get
within 0.5 of optimal by about 1,500 trips. Lesson 029 needed a bonus
three times bigger and three times as many trips to get REINFORCE
there. Same policy, same exploration; the only difference is how each
step gets judged.

## 2. What the critic buys, and what it costs

Why is it so much better? Take 2,000 trips of the random rider and,
because we have the model, the **true** advantage A(s, a) of every
step. Then score four ways of estimating it:

```
  Monte Carlo: G_t - V(s_t)                            -> bias  +0.21 | RMS error  3.70
  TD error, perfect critic                             -> bias  +0.01 | RMS error  0.97
  TD error, critic after 20 trips                      -> bias  -1.04 | RMS error  2.39
  TD error, critic stuck at 0                          -> bias  -1.83 | RMS error  3.68
```

- **Monte Carlo** (REINFORCE with the best possible baseline) is
  unbiased; the +0.21 is sampling noise, and it heads to zero with more
  trips. But its typical error is 3.7, because G_t carries every skid
  for the rest of the trip.
- **TD with a perfect critic** is also unbiased, and its error is
  **four times smaller**. It looks one step ahead and lets V(s') stand
  in for everything after. Only the noise of a single step is left.
- **TD with a half-trained critic** is **biased**: the critic's
  mistakes become the actor's mistakes. After 20 trips V is too
  optimistic, so delta reads as "worse than expected" too often.
- **A critic stuck at 0** is no better than Monte Carlo on error, and
  it's biased too.

That's the trade in one table. **Monte Carlo: no bias, lots of
variance. TD: little variance, bias wherever the critic is wrong.** In
practice the critic learns quickly, the bias shrinks as it does, and
the variance saving wins, as section 1 showed. (There's a dial between
the two, n-step returns and GAE, which look a few steps ahead before
trusting the critic. You'll see GAE inside PPO.)

## 3. A reward with a loophole

Now the reward. Suppose the depot manager wants riders to get to the
depot faster, and writes a bonus: **+4 every time a rider arrives at
(2, 5)**, the cell just above the depot. "Nearly there, well done."
It's well meant. Here's what it does to the best policy, computed
exactly:

```
  best policy for the true reward                      -> >>>>>v  ^##v#v  >>>>>v  ^HHHHG
  best policy for the bonus reward                     -> >>>>>v  ^##^#v  ^>>>>^  ^HHHHG
  true-best: bonus return | true return | home in 50   ->  -3.08 |  -4.90 | 57.5%
  bonus-best: bonus return | true return | home in 50  ->  -2.59 | -18.17 |  0.0%
```

Look at (2, 5) in the second picture: **up**, away from the depot. And
(1, 5) says down. The best way to collect the bonus is to arrive at
(2, 5), leave, and arrive again, for ever. It never delivers (0% home
within 50 moves) and its true return is -18.2, worse than random. By
the reward we wrote, it's *better* than the honest policy (-2.59
against -3.08). The agent isn't cheating. We asked for this.

Now train actor-critic on the bonus reward, five seeds:

```
    after 1,000 trips: true return | home in 50        ->  -6.86 | 50.7%
    after 2,000 trips: true return | home in 50        ->  -7.07 | 51.8%
    after 3,000 trips: true return | home in 50        ->  -7.93 | 49.6%
    after 4,000 trips: true return | home in 50        -> -15.62 |  1.7%
    after 4,000 trips: bonus return it optimised       ->  -2.95
```

For 3,000 trips it looks fine: deliveries around half, like the honest
learner. Then, as the entropy bonus fades and the policy sharpens,
**every seed finds the loop**, and deliveries collapse to 1.7%. It
took a while because from the start the loophole is only worth 0.5 of
discounted reward more than delivering, and it sits at the far end of
town. Train less and you'd have shipped this reward thinking it was
fine. Train more and it fails. **Better optimisation exposes worse
rewards.**

This is **reward hacking** (also called specification gaming), and
it's not a toy problem. Boat-racing agents that circle forever hitting
the same reward targets, a simulated robot hand that learned to hover
between the camera and a ball so it only *looked* like it was holding
it, language models that learn that confident, long answers
please a reward model: all the same thing. The agent found what we
paid for.

## 4. The same intention, written as a potential

The bonus had a bug: it paid for arriving, and charged nothing for
leaving. Make it fair and the loop is worthless. There's a general
form for that, **potential-based shaping** (Ng, Harada and Russell,
1999). Pick any function Phi(s) of the state, with Phi = 0 at the
ends, and add

```
  F(s, s') = gamma Phi(s') - Phi(s)
```

to every reward. Along any trip the extra terms telescope:
sum_t gamma^t F = -Phi(start), a constant. A constant can't change
which policy is best, so the **optimal policy is guaranteed to be
unchanged**. Two versions: the nearly-there bonus done properly
(Phi = 4 at (2, 5), so you're paid 3.8 for arriving and charged 4 for
leaving), and a distance hint (Phi = minus the distance to the depot):

```
  no shaping: same best policy as true reward?         -> yes
  no shaping: after 1,000 / 4,000 trips                -> true V(start)  -6.48 /  -5.10 | home in 50 49.6% / 53.9%
  Phi = 4 at (2, 5): same best policy as true reward?  -> yes
  Phi = 4 at (2, 5): after 1,000 / 4,000 trips         -> true V(start)  -6.42 /  -5.10 | home in 50 50.4% / 53.9%
  Phi = -distance: same best policy as true reward?    -> yes
  Phi = -distance: after 1,000 / 4,000 trips           -> true V(start)  -6.52 /  -5.10 | home in 50 49.6% / 53.9%
```

Same best policy, exactly as promised, and no loop after 4,000 trips.

Also notice what *didn't* happen: shaping didn't speed anything up.
That's an honest result, not a failure. Shaping helps when reward is
rare and the learner can't tell good states from bad for a long time.
Here every move already costs -1 and the critic learns V quickly, which
is itself a learned potential. Shaping is a safe way to add hints, not
a guaranteed shortcut. Without the potential form, though, it's a way
to add bugs.

## 5. A dashboard that would have caught it

In section 3 we had the model, so we could compute "home in 50"
exactly. Real projects don't. What could the agent's own logs have
told us? The last 500 trips of a 4,000-trip run, seed 0:

```
  true reward: length | reached depot | return         ->   6.4 | 49.6% |  -5.61
  true reward: hit 200-step cap | mean |TD error|      ->  0.0% | 2.36
  bonus reward: length | reached depot | return        ->  70.3 |  5.2% |  -2.79
  bonus reward: hit 200-step cap | mean |TD error|     -> 18.8% | 2.72
```

The **return** column alone says the bonus agent is doing better
(-2.79 against -5.61). Everything else says something is badly wrong:
trips eleven times longer, almost one in five hitting the step limit,
deliveries down to 5%. The lesson: **always log at least one number you
care about that the agent is not optimising**: deliveries, trip
length, anything outside the reward. When the reward goes up and the
outcome goes down, believe the outcome.

The other common failure is the learner itself. Actor-critic has two
step sizes, and they have to suit each other (true reward, 2,000 trips,
five seeds):

```
  actor lr 0.1, critic lr 0.1                          -> V(start) mean  -5.16 | worst  -5.19 | entropy 0.53
  actor lr 0.1, critic lr 0.001                        -> V(start) mean  -6.72 | worst  -7.52 | entropy 0.53
  actor lr 0.1, critic lr 1.0                          -> V(start) mean  -8.26 | worst -10.25 | entropy 0.58
  actor lr 1.0, critic lr 0.1                          -> V(start) mean  -7.04 | worst  -9.61 | entropy 0.18
```

A **lazy critic** (0.001) stays biased for the whole run, and the
actor follows its wrong opinions. A **jumpy critic** (1.0) is lesson
028's alpha = 1 bug: every verdict is the last sample, and some seeds
end in the drain. A **hasty actor** (1.0) collapses (entropy 0.18)
before the critic knows anything, lesson 029's premature certainty
again. The usual rule of thumb is a critic at least as fast as the
actor, so the judge is ready before the defendant changes.

Here's the checklist these three lessons have built, with the tell for
each:

| Failure | What you see in the logs |
|---------|--------------------------|
| Reward hacking | Return rises while an outside metric falls; trips get long or strange |
| Premature collapse | Entropy drops to near 0 early; return plateaus at a poor level |
| High-variance gradients | Return curve jagged; different seeds end in very different places |
| Bad critic | TD errors not shrinking, or values outside what any return could be |
| Not enough exploration | Visit counts of zero for some state-action pairs (lesson 028) |

And one rule above all: **run several seeds**. Every result in this
lesson is five seeds, and several of them would have told a different
story with one.

## 6. Problems that shouldn't be RL

RL is the right tool when **your actions change what you'll see
next**, the payoff is **delayed**, and you **can afford to try things**
(a simulator, or real trials where mistakes are cheap). Take away any
of those and something simpler is better:

| The situation | Use instead |
|---------------|-------------|
| You have labelled examples of the right answer | Supervised learning (first course) |
| Each decision's payoff is immediate and doesn't affect the next one | A contextual bandit, or an A/B test (lesson 007) |
| You know the dynamics (the "P" table) | Planning or optimisation (lesson 027's value iteration) |
| You only have logs, and can't experiment | Off-policy evaluation and causal inference (phase 1), very carefully |
| Mistakes are dangerous and there's no simulator | Don't learn by trial and error; use rules, human review, or a conservative policy |
| You can't write down what "good" means | Fix that first; RL will optimise whatever you write (section 3) |

Most "should we use RL for this?" questions in industry are a bandit
or a forecasting problem in disguise: which offer to show, which price
to try, which email to send. Ask "does this choice change the next
situation, in a way that matters later?". If not, you don't need
returns, discounts or critics, and you'll get a better answer with
much less data.

## What to remember

- **Actor-critic** = a policy (actor) plus a learned V(s) (critic).
  The TD error delta = r + gamma V(s') - V(s) judges each step and
  replaces REINFORCE's whole-trip return.
- The trade: **Monte Carlo is unbiased and noisy; TD is quiet and
  biased** wherever the critic is wrong. Here TD's error was 4x smaller
  with a good critic.
- An agent optimises **the reward you wrote**. A well-meant bonus with a
  loophole got 2% deliveries, and only appeared after more training.
- **Potential-based shaping**, F = gamma Phi(s') - Phi(s), can add hints
  without changing the best policy. Ad-hoc bonuses can.
- **Log an outside metric** the agent doesn't optimise, watch entropy,
  check TD errors and visit counts, and **run several seeds**.
- Use RL only when actions shape the future, payoffs are delayed, and
  you can afford to explore. Otherwise use a bandit, a planner, or
  supervised learning.

## What to do now

1. Run `lesson.py` and look at `output/actor_critic.png`.
2. Do the exercises in [`exercises.md`](exercises.md).
3. Tomorrow: lesson 031, **Exploration, generalisation and when to
   stop**, tries simple exploration strategies, tests whether a policy
   transfers to a changed town, and decides when to call an experiment
   done. Lesson 032, **Mini-project: a small agent or a small
   Transformer**, closes phase 3 with something of your own.
