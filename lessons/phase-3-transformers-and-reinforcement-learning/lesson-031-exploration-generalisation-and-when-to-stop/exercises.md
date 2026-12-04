# Lesson 031 - Exercises

Three quick checks, two hands-on experiments, and an optional puzzle.
Predict first, then run.

Activate your venv. For the hands-on tasks, copy `lesson.py` somewhere
of your own and edit the copy. From the repo root:

```bash
mkdir -p my_work_031
cp lessons/phase-3-transformers-and-reinforcement-learning/lesson-031-exploration-generalisation-and-when-to-stop/lesson.py my_work_031/
cd my_work_031
python lesson.py
```

A full run takes about twenty-five seconds. The useful pieces:
`town1` is the kiosk town, `Town.grade(pi)` returns the exact value
and chance of being home within 50 moves, `TRAIN`, `VALID` and `TEST`
are the random towns, `features(town)` builds the inputs, and
`train_features(towns, ...)` returns the learned weights.

---

## 1. One count bonus by hand

The rider stands next to the kiosk. Its Q values and try counts are:

| Action | Q(s, a) | N(s, a) |
|--------|---------|---------|
| left (to the kiosk) | 1.8 | 40 |
| up | 0.0 | 2 |
| right | 0.0 | 0 |
| down | 0.0 | 5 |

It acts greedily on Q(s, a) + c / sqrt(1 + N(s, a)).

a) With c = 3, which action does it pick?
b) Suppose that action's Q stays at 0 after the try. Which does it pick
   next time?
c) With c = 10, roughly how many tries of **right** does it make before
   going back to the kiosk?

<details>
<summary>Check yourself</summary>

a) Scores: left 1.8 + 3 / sqrt(41) = 2.27, up 3 / sqrt(3) = 1.73,
**right** 3 / 1 = 3.00, down 3 / sqrt(6) = 1.22. It tries right.

b) Right now scores 3 / sqrt(2) = 2.12, below left's 2.27, so it goes
**back to the kiosk**. A bonus of 3 buys one look around, then the
kiosk wins again. That's why section 1's bonus 3 changed nothing.

c) Left scores 1.8 + 10 / sqrt(41) = 3.36. Right scores 10 / sqrt(1 + N),
which stays above 3.36 until N = 8 (10 / 3 = 3.33). So about **eight
tries**, and the same in every other cell it reaches: enough to push
it far from the start.

</details>

## 2. How optimism wears off

Every Q starts at 10, alpha = 0.2, gamma = 0.95. Moves are free.

a) The rider makes a move into a cell whose Q values are all still 10.
   What's the new Q for that move?
b) The rider steps into the kiosk (+2, trip over). What's the new Q for
   that move? And after n kiosk visits?
c) From next to the kiosk, the depot is worth roughly 6. After how many
   kiosk visits does the kiosk move look worse than that?

<details>
<summary>Check yourself</summary>

a) Target 0 + 0.95 x 10 = 9.5, so Q = 10 + 0.2 x (9.5 - 10) = **9.9**.
That's lower than every move it hasn't tried yet (still 10), so next
time it tries something new. That's the whole trick.

b) Q = 10 + 0.2 x (2 - 10) = **8.4**. After n visits,
Q = 2 + 8 x 0.8^n.

c) 2 + 8 x 0.8^n < 6 needs 0.8^n < 0.5: n = 3 gives 0.51, n = 4 gives
0.41. So after **four** kiosk visits the kiosk stops looking like the
best idea, while the far-off moves it hasn't tried still promise
nearly 10.

</details>

## 3. Three seeds and a claim

Three seeds of a method score 62%, 75% and 77% on test.

a) What's the mean and the 95% t interval? (t = 4.30 for two degrees
   of freedom.)
b) A colleague's new method scores 80% on one seed. Can they say it's
   better?

<details>
<summary>Check yourself</summary>

a) Mean **71.3%**. Deviations -9.3, +3.7, +5.7; sample standard
deviation sqrt((87.1 + 13.4 + 32.1) / 2) = 8.1. Half-width
4.30 x 8.1 / sqrt(3) = 20.2, so **[51.1%, 91.5%]**.

b) **No.** 80% sits well inside the interval, and a single seed of the
new method has no interval at all. Run several seeds of both,
ideally on the same towns, and compare the per-town differences
(lesson 007's paired comparison).

</details>

## 4. Hands-on: how optimistic is optimistic enough?

Section 1 started every Q at 10. Try smaller and much larger starting
values.

**Predict:** for Q0 = 1, 2, 3, 5 and 50, what share of twelve seeds
ends up heading for the depot after 500 trips?

```python
def explore_opt(q0, episodes=500, seed=0, alpha=0.2):
    rng = np.random.default_rng(seed)
    Q = np.full((town1.S, A), q0)
    Q[town1.terminal] = 0.0
    for ep in range(episodes):
        s = town1.start
        for _ in range(200):
            a = int(rng.choice(np.flatnonzero(Q[s] == Q[s].max())))
            s2 = town1.move(s, a, rng)
            r = town1.reward_of[s2]
            target = r if town1.terminal[s2] else r + GAMMA * Q[s2].max()
            Q[s, a] += alpha * (target - Q[s, a])
            s = s2
            if town1.terminal[s]:
                break
    return town1.grade(greedy(Q))[0] > town1.vstar[town1.start] - 0.5

for q0 in [1.0, 2.0, 3.0, 5.0, 50.0]:
    print(q0, np.mean([explore_opt(q0, seed=sd) for sd in range(12)]))
```

<details>
<summary>Check yourself</summary>

```
1.0 0.0
2.0 0.0
3.0 1.0
5.0 1.0
50.0 0.8333333333333334
```

There's a sharp edge. At Q0 = 2 or below, the unknown promises no more
than the kiosk pays, so as soon as the kiosk is found it wins, and no
seed finds the depot. At 3, optimism is bigger than the kiosk and every
seed explores its way to the depot. At 50, the promises are so large
that they take a long time to wear off. The rider is still busy
checking corners after 500 trips, and 2 of 12 seeds haven't settled on
the depot yet.

The rule of thumb: start optimistic at about the **best return you
think is possible**. Below the best thing you've already found, it's
no exploration; far above, it's slow.

</details>

## 5. Hands-on: give the rider a map

Section 2's policy had a compass: "this move gets me closer as the crow
flies". Add one more feature, a map: "this move gets me closer by
**road** distance", the shortest safe route around walls and drains.

**Predict:** how much of the gap to the planner (78.5% against 93.0%
on test, 59.7% against 87.3% on 10x10 towns) does it close?

Paste this at the end of your copy:

```python
def add_road_feature(town):
    road = bfs(town.map, town.cells[town.goal])       # steps to the depot, avoiding # and H
    extra = np.zeros((town.S, A, 1))
    for s, rc in enumerate(town.cells):
        for a in range(A):
            nxt = town.step_to(rc, a)
            extra[s, a, 0] = road.get(nxt, 99) < road.get(rc, 99)
    town.F = np.concatenate([town.F[:, :, :6], extra], axis=2)

for t in TRAIN + TEST + BIG:
    add_road_feature(t)
w7, _ = train_features(TRAIN, episodes=3000)
pol = lambda t: policy_from_w(t, w7)
print(np.round(w7, 2))
print("test", score_towns(TEST, pol)[0], "10x10", score_towns(BIG, pol)[0])
```

<details>
<summary>Check yourself</summary>

```
[-2.37 -1.19  1.28  1.8   0.57 -3.51  8.61]
test 0.9192321905626757 10x10 0.8711454447058294
```

**91.9%** on the sealed test towns (planner 93.0%) and **87.1%** on
the bigger towns (planner 87.3%). Almost the whole gap, gone. And look
at the weights: the new road feature (+8.61) takes over, and "closer as
the crow flies" drops from +6.75 to +1.8. The learner switched to the
better input as soon as it had one.

No extra training, no new algorithm, no more seeds. One feature that
carries the right information. That's section 3's "the bottleneck
isn't training" row, made concrete. (The feature uses a map the rider
might not have in real life. Deciding what the agent can honestly know
is part of the problem.)

</details>

## 6. Optional puzzle: stop or carry on?

For each situation, say whether you'd stop, and what you'd do next.

a) Validation is still rising by about two points every check, the
   seeds agree, and you've used half your budget.
b) Training towns score 95%, validation towns 60%.
c) Five seeds finish at 40%, 75%, 76%, 77% and 78%.
d) The return the agent optimises keeps rising; deliveries are falling.
e) Validation has been flat at 78% for ten checks, train and test
   agree, and the planner gets 93%.

<details>
<summary>Check yourself</summary>

a) **Carry on.** It hasn't plateaued, and you planned for this budget.

b) **Stop training; it's a generalisation problem.** More trips will
make the training score better and the gap wider. Train on more
varied towns, or change the inputs so they carry information that
transfers (section 2).

c) **Not done.** One seed is far from the rest: look at it before
anything else. Is it stuck in a bad habit early (entropy collapse,
lesson 029), or not exploring (section 1)? Report all five, and
don't quietly drop the bad one.

d) **Stop and look at the reward.** It's lesson 030's reward hacking
tell. More training will make it worse.

e) **Stop the run.** It has plateaued. The gap to the planner is about
what the agent can see, not how long it trains (exercise 5). Change
the representation or accept the 78% if it's good enough for the
decision.

</details>
