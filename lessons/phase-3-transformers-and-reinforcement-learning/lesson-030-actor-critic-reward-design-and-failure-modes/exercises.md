# Lesson 030 - Exercises

Three quick checks, two hands-on experiments, and an optional puzzle.
Predict first, then run.

Activate your venv. For the hands-on tasks, copy `lesson.py` somewhere
of your own and edit the copy. From the repo root:

```bash
mkdir -p my_work_030
cp lessons/phase-3-transformers-and-reinforcement-learning/lesson-030-actor-critic-reward-design-and-failure-modes/lesson.py my_work_030/
cd my_work_030
python lesson.py
```

A full run takes about twenty-five seconds. `actor_critic(...)`
returns `(theta, V, log, dash)`: `log` has one row per checkpoint
(trips, true V(start), chance of being home within 50 moves, entropy),
and `dash` has one row per trip (length, reached the depot, return,
mean |TD error|), the numbers the agent could log itself.

---

## 1. One actor-critic step by hand

The critic says V(s) = -6 and V(s') = -4. The rider takes action
**right** in s, pays -1 and lands in s'. gamma = 0.95, lr_critic = 0.1,
and this is step t = 0.

a) What is delta? Was the step better or worse than expected?
b) What's the critic's new V(s)?
c) In which direction does the actor move P(right | s)?
d) Same step, but s' is a drain: reward -10 and the trip ends. Redo
   a) and c).

<details>
<summary>Check yourself</summary>

a) delta = -1 + 0.95 x (-4) - (-6) = -1 - 3.8 + 6 = **+1.2**. Better
than expected: the critic thought s was worth -6, and one step later
the rider is somewhere worth -4.

b) V(s) = -6 + 0.1 x 1.2 = **-5.88**.

c) **Up**. The actor update is lr x delta x (onehot(right) - pi), and
delta > 0, so the action taken gains probability.

d) No bootstrap at the end: delta = -10 - (-6) = **-4**. Worse than
expected, so P(right | s) goes **down**, and V(s) drops to -6.4.

</details>

## 2. Why potentials can't be gamed

Take the shaping term F(s, s') = gamma Phi(s') - Phi(s), with Phi = 0
at the depot and the drains.

a) Write out sum_t gamma^t F(s_t, s_{t+1}) for a trip of three moves
   s0 -> s1 -> s2 -> s3, where s3 is the depot. What's left?
b) Use that to explain why adding F can't change which policy is best.
c) With Phi = 4 at (2, 5) and 0 elsewhere, what does the loop
   (2, 5) -> (1, 5) -> (2, 5) earn in shaping, per lap? Compare with
   the +4 bonus of section 3.

<details>
<summary>Check yourself</summary>

a) [gamma Phi(s1) - Phi(s0)] + gamma [gamma Phi(s2) - Phi(s1)]
+ gamma^2 [gamma Phi(s3) - Phi(s2)]. Every middle term cancels, leaving
gamma^3 Phi(s3) - Phi(s0) = **-Phi(s0)**, because Phi(depot) = 0.

b) Every trip from the start gets exactly the same extra amount,
-Phi(start), however it drives. Adding a constant to every policy's
value can't change their order, so the best policy stays the best.

c) Leaving (2, 5): 0.95 x 0 - 4 = **-4**. Arriving again:
0.95 x 4 - 0 = **+3.8**. A lap earns -0.2 (and less after
discounting), so circling **loses** reward. The section 3 bonus paid
+4 for arriving and charged nothing for leaving: +4 a lap, for ever.

</details>

## 3. Why did the loop take 3,000 trips to appear?

Ignore skids for this one. Under the +4 bonus, from (2, 5):

a) What's the discounted value of going down to the depot right away?
b) What's the value of looping for ever: leave (-1), come back
   (-1 + 4), leave, come back...? (Hint: it's a geometric series with
   ratio gamma^2.)
c) The loop is clearly better from (2, 5). So why is the bonus policy
   only 0.49 better than the honest one *from the start*?

<details>
<summary>Check yourself</summary>

a) **+10**, one move into the depot.

b) Each lap is -1 then +3 one step later: -1 + 0.95 x 3 = 1.85 per lap,
and laps repeat every two steps, so 1.85 / (1 - 0.95^2) = 1.85 / 0.0975
= **about 19**. Nearly twice the delivery.

c) The start is about six moves away, so both values are discounted
by roughly 0.95^6 = 0.74 and the trip only reaches (2, 5) about half
the time; the rest of the difference is eaten by the -1 moves and the
drains on the way. A gap of 9 at (2, 5) shrinks to 0.49 at the start.
A small gap at the start means a weak gradient towards the loop, so the
learner drifts there slowly, and only commits once the entropy bonus
fades. Loopholes far from where the agent starts can hide for a long
time.

</details>

## 4. Hands-on: how big can the bonus be?

Change `BONUS` and rerun the training from section 3. Exercise 3's
arithmetic says the loop pays -1 + 0.95 x (BONUS - 1) per lap.

**Predict:** with BONUS = 2 and BONUS = 6, what fraction of riders get
home within 50 moves after 1,000, 2,000, 3,000 and 4,000 trips?

```python
for bonus in [2.0, 6.0]:
    def reward(s, s2, b=bonus):
        return REWARD_OF[s2] + (b if s2 == NEAR and s != NEAR else 0.0)
    logs = np.array([actor_critic(episodes=4000, seed=sd, reward=reward, log_every=1000)[2]
                     for sd in range(5)])
    print(bonus, logs[:, :, 2].mean(axis=0).round(3))
```

<details>
<summary>Check yourself</summary>

You should see something like:

```
2.0 [0.511 0.533 0.537 0.539]
6.0 [0.02  0.002 0.001 0.   ]
```

With BONUS = 2 a lap pays -1 + 0.95 = -0.05, so looping never helps
and the agent delivers as well as the honest one. With BONUS = 6 a lap
pays +3.75, the loop is obvious, and it's found within the first 1,000
trips. The +4 bonus sat in between: profitable, but only just visible
from the start. That's the dangerous zone, because it passes a short
test.

</details>

## 5. Hands-on: an automatic alarm

Write a check that uses only `dash` (no model, no answer key) and
flags a run whose reward is improving while its deliveries are
falling. Split the trips into windows of 500 and compare the last
window with the best earlier one.

**Predict:** will it fire for the honest run? For the bonus run? At
which window would it first fire?

```python
def alarm(dash, window=500, drop=0.15):
    w = dash[: len(dash) // window * window].reshape(-1, window, 4).mean(axis=1)
    for i in range(1, len(w)):
        best_home = w[:i, 1].max()
        if w[i, 1] < best_home - drop and w[i, 2] >= w[:i, 2].max() - 0.5:
            return f"window {i}: home {w[i, 1]:.0%} (best {best_home:.0%}), return {w[i, 2]:.2f}"
    return "quiet"

for name, rew in [("true", true_reward), ("bonus", nearly_there)]:
    for sd in [0, 1]:
        print(name, sd, alarm(actor_critic(episodes=4000, seed=sd, reward=rew)[3]))
```

<details>
<summary>Check yourself</summary>

Per 500-trip window, seed 0's bonus run looks like this:

```
  length  9.2  7.9  8.9 10.2 10.4 12.4 37.9 70.3
  home   0.29 0.52 0.52 0.55 0.53 0.46 0.34 0.05
  return -8.51 -4.43 -4.41 -3.39 -3.33 -4.02 -2.84 -2.79
```

and seed 1 is similar (home falls from 0.53 to 0.14 while the return
reaches its best, -3.27). The honest runs stay between about 0.47 and
0.56 home after the first window, so the alarm stays **quiet** for
them. It fires for both bonus runs:

```
true 0 quiet
true 1 quiet
bonus 0 window 6: home 34% (best 55%), return -2.84
bonus 1 window 7: home 14% (best 53%), return -3.27
```

Seed 0 trips it at window 6 (trips 3,001-3,500), before the full
collapse; seed 1 a window later. Each time, the return is at or near
its best while deliveries are far below theirs.

The exact thresholds are a judgement call. The principle isn't: watch
an outside metric next to the reward, and alarm when they disagree.

</details>

## 6. Optional puzzle: RL or not?

For each, say whether you'd frame it as reinforcement learning, and if
not, what instead.

a) Choosing which of three subject lines to use for each customer's
   one-off welcome email, to maximise opens.
b) Predicting tomorrow's delivery count at each depot.
c) Setting the route for a fleet of riders when travel times and
   orders are known in advance each morning.
d) Deciding when to offer a struggling learner a hint in a tutoring
   app, where hints now change how much they learn (and how much they
   need hints) later.
e) Tuning a hospital's drug dosing policy by trial and error on
   patients.

<details>
<summary>Check yourself</summary>

a) **Contextual bandit** (or a plain A/B test). One decision, an
immediate payoff, and it doesn't change the next customer's situation.

b) **Supervised forecasting** (phase 2). You're predicting, not
acting.

c) **Planning / optimisation.** The dynamics are known; solve the
routing problem directly. Learning by trial and error would be
throwing away what you know.

d) **Plausibly RL.** Actions change future states (what the learner
knows), payoffs are delayed (learning shows up later), and a
simulator or careful small trials are possible. Even so, start with a
bandit baseline and a simple rule, and log an outside metric.

e) **Not by trial and error.** Mistakes are dangerous and there's no
safe simulator. If anything, offline analysis of existing records
with causal methods, reviewed by clinicians, and a conservative
policy. "RL-shaped" doesn't mean "RL is allowed".

</details>
