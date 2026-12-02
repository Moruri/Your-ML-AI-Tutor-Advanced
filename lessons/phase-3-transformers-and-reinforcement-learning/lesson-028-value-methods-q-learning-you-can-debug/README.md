# Lesson 028 - Value methods: Q-learning you can debug

**Phase 3 - Transformers, efficient training and reinforcement learning** | Week 3, Day 4 | Wednesday 2026-12-02

> **Goal:** Implement tabular Q-learning and watch the value function
> fill in.

Time: about 90 minutes to read and run, plus the exercises. Needs only
`numpy` and `matplotlib`; the script takes about ten seconds on a
laptop CPU.

---

Lesson 027 found the best way across the grid town by value iteration,
and value iteration needs the whole transition table P(s' | s, a). An
agent in the real world never gets that table. It gets to try things:
push right, see where it ends up, see the reward, and go again.

**Q-learning** learns from exactly that, one step at a time, and with
enough steps it converges to the same answer value iteration gives.
That's the theory. In practice RL code is famously hard to debug: it
runs, it prints numbers, and the numbers are quietly wrong. So this
lesson keeps lesson 027's exact answers beside the learner as an
**answer key**, watches Q fill in, then plants the classic bugs one at
a time so you'll recognise them in code where no answer key exists.

## How to follow along

Venv active, `python` in the repo root:

```bash
python lessons/phase-3-transformers-and-reinforcement-learning/lesson-028-value-methods-q-learning-you-can-debug/lesson.py
```

It saves `output/q_learning.png`: how wrong Q is over training, and how
good the policy it implies is, for the correct learner and each bug.
Everything is seeded, so your numbers should match these closely.

## 0. The answer key

Same town, same rules: slip 0.2, gamma 0.95, -1 a move, +10 at the
depot, -10 in a drain.

```
  ......
  .##.#.
  ......
  SHHHHG
```

Instead of one value per state, Q-learning keeps one per **(state,
action) pair**:

```
  Q(s, a) = expected return if you take a in s, then act optimally
```

With the model we can compute the true one, Q*(s, a) = R(s, a) +
gamma sum_s' P(s' | s, a) V*(s'):

```
  V*(start) = max_a Q*(start, a)                       -> -4.901
  Q*(start, .) for up / right / down / left            -> -4.90 / -8.98 / -6.09 / -5.51
  optimal policy                                       -> >>>>>v  ^##v#v  >>>>>v  ^HHHHG
```

Why Q and not V? Because acting on V needs the model: to pick the best
action from V you have to know where each action leads. Acting on Q
doesn't: **the best action is just argmax_a Q(s, a)**. That's what makes
Q the natural thing to learn when you don't have P.

The agent code only sees a `Town` object with `reset()` and
`step(a) -> (next state, reward, done)`, the same interface as most RL
libraries. The tables P and R are used only by us, the debuggers, to
compute Q* and to score policies exactly.

## 1. One update by hand

Q-learning sees one transition (s, a, r, s') and nudges one number:

```
  Q(s, a) <- Q(s, a) + alpha [ r + gamma max_a' Q(s', a') - Q(s, a) ]
```

The bracket is the **TD error** (temporal difference): the gap between
what Q(s, a) predicted and a slightly better guess, the **target**
r + gamma max_a' Q(s', a'). It's lesson 027's G_t = r_t + gamma G_{t+1},
with the unknown future return replaced by our current estimate of it.
Using your own estimates to update your estimates is called
**bootstrapping**.

```
  transition                                           -> (2, 0) --right--> (2, 1), reward -1.0
  target r + gamma max_a' Q(s', a')                    -> -1.0 + 0.95 x -1.5 = -2.425
  TD error (target - Q(s, a))                          -> -2.425
  new Q(s, a) with alpha 0.1                           -> -0.2425
  if s' were terminal, the target would be             -> just r: nothing comes after the end
```

Q(s, a) started at 0, the target said -2.425, and with step size
alpha = 0.1 it moves a tenth of the way. Why only a tenth? Because the
road is wet. One transition is one sample; next time the same push
might skid. A small alpha averages over many samples.

The last line is the most-forgotten rule in RL: **at a terminal state
there is no next action**, so the target is r alone. Section 4 shows
what happens when you forget.

The agent also has to choose actions while learning. We use
**epsilon-greedy**: with probability epsilon pick a random action,
otherwise the current best one (ties broken at random). Without the
random part, it may never try the action that would have been better.

## 2. Training, with the answer key beside it

Five thousand trips, alpha 0.1, epsilon 0.1, every Q starting at 0.
Every 50 trips we measure two things the agent itself can't see: the
largest error max |Q - Q*| over road cells, and the **true value of
the greedy policy** argmax Q, computed exactly with lesson 027's
linear solve.

```
  after    50 trips                                    -> max |Q - Q*|   7.46 | greedy policy's true V(start) -12.574
  after   100 trips                                    -> max |Q - Q*|   7.46 | greedy policy's true V(start) -18.019
  after   200 trips                                    -> max |Q - Q*|   7.46 | greedy policy's true V(start)  -5.049
  after   500 trips                                    -> max |Q - Q*|   5.73 | greedy policy's true V(start)  -5.049
  after  1000 trips                                    -> max |Q - Q*|   5.73 | greedy policy's true V(start)  -5.049
  after  2000 trips                                    -> max |Q - Q*|   5.73 | greedy policy's true V(start)  -4.901
  after  3000 trips                                    -> max |Q - Q*|   2.96 | greedy policy's true V(start)  -8.345
  after  5000 trips                                    -> max |Q - Q*|   1.93 | greedy policy's true V(start)  -5.534
  answer key V*(start)                                 -> -4.901
```

Three things to notice.

**The policy gets good long before the values do.** By 200 trips the
greedy policy is worth -5.05, within 0.15 of optimal, while some Q
values are still off by 7. You need the *ranking* of actions right,
not the numbers.

**It doesn't settle.** At 2,000 trips the policy is exactly optimal;
at 3,000 it's much worse (-8.3); at 5,000 it's -5.5. With a constant
alpha, every skid keeps knocking the estimates around, and where two
actions are close the argmax flips back and forth. Lesson 027 showed
the drain route (-5.05) and the top route (-5.51) are close, so this
town is full of close calls.

**The biggest errors live where the agent rarely goes:**

```
  learned greedy policy                                -> >>>>>v  ^##^#v  ^^>>>v  ^HHHHG
  same as the optimal one on every road cell?          -> False
  worst (state, action) and how often it was tried     -> (2, 4) up: error 1.93, 223 visits
  max error on pairs tried 500+ times                  -> 1.31 (17 pairs)
```

Pushing up at (2, 4) means bumping into a building: a bad action the
agent mostly avoids, so its estimate is based on few samples. That's
normal and mostly harmless. A Q-value is only as good as the number of
times you've tried it, which is why "how many visits?" is the first
question to ask of a suspicious value.

## 3. Watching the values fill in

Here's max_a Q(s, a), the agent's estimate of V, at five points in
training (excerpt):

```
   after 10 trip(s):
       -0.3  -0.3  -0.2  -0.1  -0.1  -0.1
       -0.4    ##    ##   0.0    ##  -0.1
       -0.4  -0.2  -0.1   0.0  -0.1   0.0
       -1.8     H     H     H     H     G
   after 100 trip(s):
       -4.1  -3.6  -2.8  -2.1  -0.5   1.8
       -4.6    ##    ##  -2.1    ##   5.3
       -4.8  -4.2  -3.4  -0.2   4.6   8.6
       -5.7     H     H     H     H     G
   after 5000 trip(s):
       -1.4  -0.2   0.9   2.1   4.4   5.9
       -2.4    ##    ##   0.9    ##   7.7
       -3.4  -2.6  -0.5   3.7   6.8   9.3
       -6.2     H     H     H     H     G
   answer key V*:
       -1.7  -0.3   1.0   2.3   4.0   5.5
       -2.8    ##    ##   1.1    ##   7.4
       -3.3  -2.1  -0.0   2.5   5.6   9.2
       -4.9     H     H     H     H     G
```

After one trip, everything still shows 0.0 (see the full output): the
trip's bad news went into the actions it tried, and max over actions
picks an untried one still at 0. After ten trips, the -1s have started
to sink in everywhere. After a hundred, **good news is spreading
backwards from the depot**: 8.6 next to it, 5.3 above that, 1.8 above
that, and still negative on the far side of town. Each update only
looks one step ahead, so the +10 travels back one cell at a time, on
the trips that happen to pass that way. After 5,000 trips the table
looks like the answer key, to within about half a unit on the cells
the agent uses.

That backwards spread is the same thing value iteration did in lesson
027's sweeps. Q-learning does it with samples instead of sums, so it's
slower and noisier, but it never needed P.

## 4. Three planted bugs, and what each looks like

Same seed, same 5,000 trips, one thing broken each time:

```
  correct (alpha 0.1, eps 0.1, Q0 = 0)                 -> Q(start)  -6.21 | err, common pairs  1.31 | greedy V(start)  -5.53
  bug: bootstrap through the end, Q0 = +20             -> Q(start)   9.58 | err, common pairs 19.07 | greedy V(start)  -5.05
  bug: no exploration, Q0 = -30                        -> Q(start) -11.54 | err, common pairs  5.45 | greedy V(start) -13.10
     road (state, action) pairs never tried            -> 63 of 64
     what it did instead                               -> (3, 0) down x 50,676
  bug: alpha = 1 (trust every trip fully)              -> Q(start) -10.00 | err, common pairs  7.16 | greedy V(start)  -9.53
```

**Bootstrapping through the end.** The code forgets the `done` check,
so the target at a drain is -10 + 0.95 x Q(drain), and the Q values of
terminal states are never updated, so they stay at whatever they
started at: +20. A drain now looks like -10 + 19 = +9. The values are
all inflated by about 15 (Q(start) is +9.6 against a true -4.9), yet
the greedy policy is still decent, because the depot got the same
boost. **Values wrong, policy fine** is the dangerous kind of bug: it
passes the "does it get home?" check and fails the moment someone uses
the numbers. The tell: values that are impossible. The best any trip
can earn here is +10, so Q(start) = 9.6 can't be right.

**No exploration.** With epsilon 0 and every Q starting at -30, the
first action tried at the start (down, into the edge of the map) gets
updated to something better than -30, so it becomes the best action,
so it's chosen again, for ever: 50,676 times, until each trip ends with
a skid into the drain. 63 of the 64 road pairs were **never tried**.
(Starting at 0 instead happens to explore on its own here, because
every real reward is negative and untried actions look better. That's
"optimism in the face of uncertainty", and it's a real technique; just
don't rely on it by accident.) The tell: the visit counts.

**alpha = 1.** Each update throws the old estimate away and keeps only
the latest sample, so Q is whatever happened last time. Q(start) is
exactly -10.00, the reward of one skid into the first drain: a single
unlucky sample has overwritten everything learned about the start. The
policy jumps around (the red line in the figure) and never settles.
The tell: values that jump by whole rewards between checks.

None of these crash. All of them produce a table of plausible-looking
numbers. The three tells, **impossible values, zero visits and jumpy
estimates**, are checks you can run on any RL agent, with or without
an answer key.

## 5. Noise, step sizes and learning from someone else's driving

Section 2's learner kept wobbling. The standard fix is to shrink alpha
for each pair as it gets tried more:

```
  constant alpha 0.1 (from section 2)                  -> Q(start)  -6.21 | err, common pairs  1.31 | greedy V(start)  -5.53
  alpha = 0.4 / n^0.6, n = tries of that pair          -> Q(start)  -5.00 | err, common pairs  0.45 | greedy V(start)  -5.05
```

Big steps early (learn fast while estimates are rubbish), small steps
late (average away the skids). The error on common pairs falls from
1.31 to 0.45. The theory says Q-learning converges to Q* if every pair
is tried infinitely often and the step sizes shrink, but not too fast
(their sum must be infinite, the sum of their squares finite); an
exponent between 0.5 and 1 satisfies both. The flip side: pairs tried
rarely get small steps on few samples, so in the figure the decaying
learner's *worst* error over all pairs stays higher.

Finally, a property that makes Q-learning special. Let the rider act
**completely at random**, epsilon = 1, and learn anyway:

```
  Q-learning, epsilon 1                                -> Q(start)  -5.92 | greedy V(start)  -4.90 | its own trips -12.48
  SARSA, epsilon 1                                     -> Q(start) -10.37 | greedy V(start) -10.02 | its own trips -12.48
  for reference: V*(start) / random policy's V(start)  -> -4.90 / -12.48
```

Its own trips are terrible (-12.48, a random walk into the drains), but
the greedy policy it learned is **exactly optimal**. That's because the
target uses max_a' Q(s', a'): it asks "what if I acted best from
here?", whatever the agent actually did next. Q-learning is
**off-policy**: it learns about the greedy policy from someone else's
behaviour.

**SARSA** is the same update with one change: the target uses the
action the agent *will actually take* next, r + gamma Q(s', a'). It's
**on-policy**: it learns the value of the policy it follows, random
driving included. Its numbers are closer to the random policy's (its
greedy choice is one step of improvement on random, worth -10.0). With
a small epsilon the two learners nearly agree here; where they differ,
SARSA prefers routes that are safe *given that it will sometimes
stumble*, and Q-learning prefers routes that are best if it never
does.

Off-policy learning is what lets an agent learn from logs, old
policies, or a human's driving. It's powerful and, once a neural
network replaces the table, notoriously unstable. Here, with a table,
it just works.

## What to remember

- **Q(s, a)** is the expected return of taking a in s and acting well
  afterwards. Acting on Q needs no model: pick argmax_a Q(s, a).
- **Q-learning**: Q(s, a) += alpha [r + gamma max_a' Q(s', a') - Q(s, a)].
  At a terminal s', the target is **r alone**.
- **Explore**, with epsilon-greedy or optimistic starting values, or
  some actions are never tried and their values never learned.
- The **policy converges before the values**, and with a constant
  alpha neither fully settles. Shrink alpha per pair to average out
  noise.
- Debug with **visit counts**, **impossible values** (outside what any
  return could be) and **jumpy estimates**. When you can, build a tiny
  version with a known answer and check against it.
- Q-learning is **off-policy** (learns the greedy policy whatever you
  do); **SARSA** is on-policy (learns the policy you follow).

## What to do now

1. Run `lesson.py` and look at `output/q_learning.png`.
2. Do the exercises in [`exercises.md`](exercises.md).
3. Tomorrow: lesson 029, **Policy gradients and REINFORCE**, skips
   values altogether and trains the policy directly, and shows why
   variance is the enemy. Lesson 030, **Actor-critic, reward design
   and failure modes**, brings values back as a critic, watches an
   agent game a badly specified reward, and names problems that
   shouldn't be framed as RL at all.
