# Lesson 028 - Exercises

Three quick checks, two hands-on experiments, and an optional puzzle.
Predict first, then run.

Activate your venv. For the hands-on tasks, copy `lesson.py` somewhere
of your own and edit the copy. From the repo root:

```bash
mkdir -p my_work_028
cp lessons/phase-3-transformers-and-reinforcement-learning/lesson-028-value-methods-q-learning-you-can-debug/lesson.py my_work_028/
cd my_work_028
python lesson.py
```

A full run takes about ten seconds. Each call to `run(...)` is one
5,000-trip experiment, about a second, so the hands-on tasks just call
it with different arguments.

---

## 1. Two updates by hand

The agent is in state s, with Q(s, a) = -3 for the action it took. It
gets reward -1 and lands in s', where the four Q values are
[-2, -4, -1, -5] (up, right, down, left). gamma = 0.95, alpha = 0.5.

a) What's the Q-learning target, and the new Q(s, a)?
b) The agent's epsilon-greedy rule then picks **right** in s'. What
   would SARSA's target and new Q(s, a) be?
c) If s' were the depot, what would both targets be?

<details>
<summary>Check yourself</summary>

a) Target = -1 + 0.95 x max(-2, -4, -1, -5) = -1 + 0.95 x (-1) =
**-1.95**. New Q = -3 + 0.5 x (-1.95 - (-3)) = -3 + 0.525 = **-2.475**.

b) SARSA uses the action actually chosen: target = -1 + 0.95 x (-4) =
**-4.8**. New Q = -3 + 0.5 x (-1.8) = **-3.9**. SARSA is pessimistic
here because it knows it's about to take a poor exploratory action.

c) The reward alone, -1 (or whatever the depot pays). There is no next
action and nothing to bootstrap from.

</details>

## 2. What values are possible?

In this town, with gamma = 0.95:

a) What's the highest return any trip can possibly get? Any Q value
   above that is a bug.
b) What's the lowest? Think about a rider who never ends the trip.
c) Section 4's bootstrapping bug gave Q(start) = 9.58. Is that
   impossible, or just unlikely?

<details>
<summary>Check yourself</summary>

a) +10: the depot on the very first move with no costs before it. It
can't actually happen from the start (the depot is five cells away),
so from the start the real ceiling is lower still.

b) Every move costs 1, for ever: -1 - 0.95 - 0.95^2 - ... =
-1 / (1 - 0.95) = **-20**. A drain stops the losses at -10. So every
correct Q in this town lies between -20 and +10.

c) Impossible from the start. The best possible trip from (3, 0) is
"up, right five times, down" with no skids: -1 x (1 + 0.95 + ... +
0.95^5) + 0.95^6 x 10 = about -5.3 + 7.4 = 2.1. A Q(start) of 9.58 can't
be an estimate of anything real. **Bounding your values from the
reward structure** takes a minute and catches a whole class of bugs.

</details>

## 3. Why the policy wins first

In section 2 the greedy policy was within 0.15 of optimal after 200
trips, while some Q values were still 7 off.

a) Why can the policy be nearly right while the values are far off?
b) Which errors matter for the policy, and which don't?
c) When would you need the values themselves to be accurate?

<details>
<summary>Check yourself</summary>

a) The policy only needs argmax_a Q(s, a) to be right in each state.
If every action's value is off by a similar amount, or the wrong
values belong to actions nobody chooses, the argmax is unaffected.

b) Errors that change the **order** of the best action and its runner
up, in states the policy actually visits. A large error on "push up
into a building" at (2, 4) doesn't matter as long as it's still below
the right action.

c) When someone uses the numbers: to forecast what a policy will earn,
to compare two policies, or as a critic that trains another model
(lesson 030). Then "values wrong, policy fine" is no longer fine.

</details>

## 4. Hands-on: the price of exploring

Exploration costs something: every random action is probably a worse
one.

1. Call `run(eps=e, alpha_decay=True)` for e in 0.01, 0.05, 0.1, 0.3,
   0.5. For each, print the greedy policy's true V(start) (`log[-1, 2]`)
   and the mean return of the agent's own last 2,000 trips
   (`online[-2000:].mean()`).
2. Predict before you run: which column gets worse as epsilon grows,
   and which doesn't?
3. Why is even epsilon = 0.01 enough here?

<details>
<summary>Check yourself</summary>

The greedy value stays between -5.05 and -4.90 for every epsilon: all
of them learn a good policy. The online return falls steadily: about
-4.9 at 0.01, -6.2 at 0.1, -8.3 at 0.3 and -10.6 at 0.5. The agent
learns just as well and *lives* much worse, because every random push
near a drain is a chance to fall in.

0.01 is enough in this town because starting Q at 0 is already
optimistic (every real return is negative), so untried actions look
attractive and get tried anyway. In real problems, especially with
positive rewards, you can't count on that. A common compromise is to
start epsilon high and decay it.

</details>

## 5. Hands-on: optimism as exploration

Section 4 showed epsilon = 0 with Q starting at -30 gets stuck.

1. Run `run(eps=0.0, q0=q, alpha_decay=True, seed=s)` for q in
   0, +10, -30 and three seeds each.
2. For each, print the greedy V(start) and the number of road
   (state, action) pairs never tried: `(visits[ROAD] == 0).sum()`.
3. Why does starting high explore, with no randomness at all?

<details>
<summary>Check yourself</summary>

Starting at -30, every seed gets stuck: 59 to 63 of the 64 road pairs
are never tried and the greedy value is between -10.8 and -17.4.
Starting at 0, all pairs or nearly all get tried and the policy is
close to optimal (-5.05 to -5.36). Starting at +10, every pair is tried
and two seeds of three end exactly optimal (-4.90). The third ends
at -10.2: with no randomness at all, one late unlucky update can still
leave a bad action on top.

An untried action keeps its starting value. If that's higher than
anything real, the greedy agent keeps being drawn to whatever it hasn't
tried, until experience has pulled every value down to its true level.
That's **optimism in the face of uncertainty**. Its weakness: it
explores everything once up front, and in a large state space
"everything" is far too much.

</details>

## 6. Optional puzzle: the optimistic max

After 1,000 trips in section 3, the estimate at (2, 1) was +0.9. The
true value is -2.1.

a) The update uses max_a' Q(s', a'). If every Q(s', a') is an unbiased
   but noisy estimate, is their max an unbiased estimate of the true
   max?
b) How does that explain values that are too high, especially near
   the drains where the outcomes are noisy?
c) Suggest a fix.

<details>
<summary>Check yourself</summary>

a) No. The max of noisy estimates is biased **upwards**: whichever
action got lucky is the one the max picks. Even if all four true
values were equal, the max of four noisy estimates would be above them
on average.

b) Every update copies that upward bias back into Q(s, a), and the
next state's max picks it up again. Near the drains, one action's
estimate can look good just because its last few tries happened not to
skid, so overestimates are largest exactly where the risk is. Over
time, with small steps, the bias shrinks, which is why the 5,000-trip
table is closer.

c) **Double Q-learning**: keep two tables, use one to choose the best
next action and the other to score it, and swap at random. Choosing
and scoring with different noise removes most of the bias. The same
idea, under the name Double DQN, is standard in deep RL.

</details>
