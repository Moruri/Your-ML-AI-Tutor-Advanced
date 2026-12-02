# Lesson 027 - What reinforcement learning is actually optimising

**Phase 3 - Transformers, efficient training and reinforcement learning** | Week 3, Day 4 | Wednesday 2026-12-02

> **Goal:** Write a Markov decision process, a return and a policy, and
> run a tiny grid-world by hand.

Time: about 75 minutes to read and run, plus the exercises. Needs only
`numpy` and `matplotlib`; no `torch` today. The script runs in a few
seconds.

---

Every model in this course so far had an answer to copy: a label, a
next token, a rating. Reinforcement learning (RL) has no answer key.
An **agent** takes an action, the world replies with a new situation
and a number called a **reward**, and the agent is judged on the
rewards it collects over time. Nobody says which action was right.

That sounds vague, and most confusion about RL comes from leaving it
vague. So today we write the whole thing down exactly, small enough to
print: a rider crossing a grid town to the depot, with open drains
along the bottom road. By the end you'll be able to say precisely
**what number an RL agent is maximising**, and you'll see that number
pick a route that ends in a drain four times in ten, on purpose.

## How to follow along

Venv active, `python` in the repo root:

```bash
python lessons/phase-3-transformers-and-reinforcement-learning/lesson-027-what-reinforcement-learning-is-actually-optimising/lesson.py
```

It saves `output/grid_values.png`: the best value and action in every
cell, for three versions of the same town. Simulated numbers may
differ slightly on your machine; the exact ones won't.

## 1. The world, written down: a Markov decision process

The town:

```
  ......      S  start          G  depot: +10, trip over
  .##.#.      #  building       H  open drain: -10, trip over
  ......      .  road: every move costs 1
  SHHHHG
```

A **Markov decision process** (MDP) is five things:

- **States** S: here, the 21 cells you can stand on (24 minus three
  buildings). Five of them, the drains and the depot, are **terminal**:
  the trip ends there.
- **Actions** A: up, right, down, left.
- **Transitions** P(s' | s, a): the chance of landing in s' if you
  push a in s. The road is wet: with probability 0.8 you go where you
  pushed, and with 0.1 each you skid sideways. Pushing into a wall or
  a building leaves you where you are.
- **Rewards** R: -1 for each move that lands on road, +10 for reaching
  the depot, -10 for a drain.
- A **discount** gamma between 0 and 1, which we'll meet in section 2.

"Markov" means the next state depends only on the current state and
action, not on how you got there. That's a modelling choice: if the
skid chance depended on your speed, the state would have to include
your speed.

Because the town is tiny, the whole MDP fits in two arrays:

```
  grid / road cells / actions                          -> 4 x 6 / 21 states / 4
  table sizes P[s, a, s'] and R[s, a]                  -> (21, 4, 21) and (21, 4)
  every P[s, a, :] sums to 1                           -> True
  from (2, 1), push right: where you end up            -> {(2, 1): 0.1, (2, 2): 0.8, (3, 1): 0.1}
  expected reward of that move R[s, a]                 -> -1.90
```

From (2, 1), the cell just above the first drain, pushing right gets
you to (2, 2) eight times in ten. One time in ten you skid up into the
building and stay put, and one time in ten you skid down into the
drain. R[s, a] = 0.9 x (-1) + 0.1 x (-10) = -1.90 is the expected
reward of that move. Terminal states are **absorbing**: they lead only
to themselves, with no more reward.

Real problems almost never hand you P. That's the whole difficulty of
RL, and lesson 028 deals with it. Today we have it, so we can compute
everything exactly and check our simulations against it.

## 2. One trip and its return

A trip produces a sequence of rewards r_0, r_1, r_2, ... The **return**
is their discounted sum:

```
  G = r_0 + gamma r_1 + gamma^2 r_2 + ...
```

Take a dry road (no skids) and the plan "up, right five times, down":

```
  plan                                                 -> up right right right right right down
  rewards on a no-slip road                            -> [-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 10.0]
  return G with gamma = 1.0                            -> 4.000
  return G with gamma = 0.9                            -> 0.629
  return G with gamma = 0.5                            -> -1.812
  gamma = 0.9 again, computed backwards                -> 0.629
```

With gamma = 1 the return is just the total: six moves at -1, then
+10. With gamma = 0.9 the +10 arrives at step 6 and is worth only
0.9^6 x 10 = 5.3 now. With gamma = 0.5 it's worth 0.16, and the trip
as a whole looks like a loss.

So **gamma is how much the agent cares about later**. Two ways to read
it:

- as patience: a reward k steps away counts gamma^k as much. Roughly,
  the agent looks 1 / (1 - gamma) steps ahead: 10 steps for 0.9, 100
  for 0.99;
- as a chance of the world ending: with probability 1 - gamma per
  step, the trip is cut short, and the return is what you expect to
  collect before then.

The backwards line uses the identity that the rest of RL is built on:

```
  G_t = r_t + gamma G_{t+1}
```

The return from now is this reward plus the discounted return from
next step. Keep it in mind for section 4.

## 3. Policies, judged by simulation

A **policy** pi says what to do in each state. It can be a table of
actions (deterministic) or a probability for each action (stochastic).
We'll compare three, with the real wet road and gamma = 0.95:

- uniformly random;
- **hug the drains**: up once, then along row 2 next to the drains,
  then down into the depot (7 moves);
- **go round the top**: up to row 0, along the top, down the right side
  (11 moves).

You can write policies as pictures of arrows, which is how `lesson.py`
does it:

```
  hug the drains     go round the top
     >>>>>v             >>>>>v
     v##v#v             ^##^#v
     >>>>>v             ^<<<>v
     ^HHHHG             ^HHHHG
```

Four thousand simulated trips each:

```
  uniformly random                                     -> mean return -12.41 +/- 0.05 | home  2.3% | drain 97.7% | 11.0 steps
  hug the drains (row 2)                               -> mean return  -5.18 +/- 0.10 | home 53.1% | drain 46.9% |  6.6 steps
  go round the top (row 0)                             -> mean return  -5.49 +/- 0.04 | home 86.4% | drain 13.6% | 12.7 steps
```

Look hard at the middle two. The top route gets the rider home 86% of
the time; hugging the drains, only 53%. Yet **hugging the drains has
the better mean return**. Not "despite" anything: that's what return
means. The top route pays for four extra moves at -1 each, and its
+10 arrives four steps later, so it's discounted by another
0.95^4 = 0.81. Meanwhile it still loses 13.6% of riders, mostly at
the very first move, where a skid right from the start lands in a
drain. Added up, the extra safety isn't worth the extra time.

The agent's objective is

```
  J(pi) = E[ G_0 ]  when you start at S and follow pi
```

the **expected discounted return**. Not "get home", not "stay safe".
If you wanted those, you'd have to put them in the rewards.

## 4. The value of a policy, exactly

Simulation is noisy and slow. With P in hand there's a better way.
Define the **value** V_pi(s): the expected return starting from s and
following pi. Take the expectation of G_t = r_t + gamma G_{t+1}:

```
  V_pi(s) = R(s, pi(s)) + gamma sum_s' P(s' | s, pi(s)) V_pi(s')
```

That's the **Bellman equation** for pi. Stack it over all 21 states and
it's a linear system, V = R_pi + gamma P_pi V, which numpy solves in
one line: V = (I - gamma P_pi)^-1 R_pi. Or start from V = 0 and keep
applying the right-hand side until nothing changes:

```
  hug the drains (row 2)                               -> V(start) exact -5.049 | sweeps -5.049 after 34 | simulated  -5.18
  go round the top (row 0)                             -> V(start) exact -5.509 | sweeps -5.509 after 43 | simulated  -5.49
  uniformly random                                     -> V(start) exact -12.482 | simulated -12.41
```

Three methods, one answer. The simulations agree with the exact values
to within about two standard errors, which is how you know both are
right. The sweeps converge because each one shrinks the error by a
factor of gamma: that's what discounting buys you mathematically, as
well as behaviourally.

For the random policy, "pi(s)" is a quarter of each action, so P_pi and
R_pi are just the averages over actions.

## 5. The best policy, and what it depends on

Now replace "follow pi" with "do the best thing":

```
  V*(s) = max_a [ R(s, a) + gamma sum_s' P(s' | s, a) V*(s') ]
```

That's the **Bellman optimality equation**. It isn't linear any more,
but the same sweep trick works: **value iteration**. Start at zero,
apply the right-hand side to every state, repeat.

```
  sweeps to converge / V*(start)                       -> 43 / -4.901
      >>>>>v
      ^##v#v
      >>>>>v
      ^HHHHG
  'round the top' against the best policy, V(start)    -> -5.509 vs best -4.901
```

The best policy hugs the drains, but it's smarter than our hand-written
version off the main path: if a skid throws the rider up to (1, 0), it
switches to the top route instead of coming back down. That's worth
0.15 over our "hug" policy. The policy we'd probably have chosen
ourselves, round the top, is 0.6 worse.

Then the main point of the lesson. Keep the town, change the numbers:

```
  slip 0.2, gamma 0.95, step cost 1                    -> first move up    | from (2,0): row 2 (drains) | home 57.2% drain 42.8%
  no slip,  gamma 0.95, step cost 1                    -> first move up    | from (2,0): row 2 (drains) | home 100.0% drain  0.0%
  slip 0.1, gamma 0.95, step cost 1                    -> first move up    | from (2,0): row 2 (drains) | home 78.2% drain 21.8%
  slip 0.2, gamma 0.99, step cost 0                    -> first move left  | from (2,0): row 0 (top)    | home 100.0% drain  0.0%
  slip 0.2, gamma 0.5,  step cost 1                    -> first move left  | from (2,0): row 0 (top)    | home 96.2% drain  3.8%
  slip 0.2, gamma 0.95, step cost 5                    -> first move right | from (2,0): down           | home  0.1% drain 100.0%
```

Read them one at a time:

- **The default** takes a 43% chance of the drain because, at -1 a
  move and gamma 0.95, time costs more than risk.
- **Less slip** makes the same route safer; the policy doesn't change,
  its outcomes do.
- **No step cost, nearly no discount**: now time is free, so the agent
  takes the long safe way. And look at its first move: **left**,
  into the wall. Pushing left from the start can't skid into the
  drain (a skid goes up, or down into the edge), so the agent shoves
  the wall until a skid carries it up to (2, 0). Nobody told it about
  that trick; it falls out of the maths. Agents find every loophole in
  the rules you wrote, which is the theme of lesson 030.
- **Gamma 0.5** is short-sighted: the +10 at the depot is many steps
  away and barely counts, while a drain next move counts in full. So
  it does the wall trick too, and rides the top road.
- **Step cost 5**: the rider dives straight into the drain. -10 once
  is better than -5 for every move of the trip. That isn't a bug in
  the solver. It's a bug in the rewards, and the solver found it
  faithfully.

`output/grid_values.png` shows V* and the best action in every cell
for the default, the dry road, and step cost 5.

## What to remember

- An **MDP** is states, actions, transition probabilities P(s' | s, a),
  rewards and a discount gamma. "Markov": the state has to carry
  everything that matters for what happens next.
- The **return** is G = r_0 + gamma r_1 + gamma^2 r_2 + ..., and
  G_t = r_t + gamma G_{t+1}. Gamma sets how far ahead the agent looks,
  about 1 / (1 - gamma) steps.
- RL maximises the **expected discounted return**, J(pi) = E[G_0]. Not
  success rate, not safety: only what's in the rewards.
- The **value** V_pi(s) satisfies the Bellman equation; with the model
  you can get it exactly with a linear solve or by sweeps, and check a
  simulation against it.
- **Value iteration** applies V(s) <- max_a [R + gamma P V] until it
  stops changing, and gives the optimal policy.
- Change gamma, the step cost or the dynamics and the **optimal
  behaviour changes**, sometimes into something you'd never want.
  Writing the rewards is writing the goal.

## What to do now

1. Run `lesson.py` and look at `output/grid_values.png`.
2. Do the exercises in [`exercises.md`](exercises.md).
3. Next: lesson 028, **Value methods: Q-learning you can debug**, takes
   the transition table away. The agent learns from its own trips
   only, and we use today's exact answers as the answer key to catch
   it going wrong.
