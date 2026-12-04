# Lesson 031 - Exploration, generalisation and when to stop

**Phase 3 - Transformers, efficient training and reinforcement learning** | Week 3, Day 6 | Friday 2026-12-04

> **Goal:** Try simple exploration strategies, test whether the policy
> transfers, and know when to call the experiment done.

Time: about 90 minutes to read and run, plus the exercises. Needs only
`numpy` and `matplotlib`; the script takes about twenty-five seconds
on a laptop CPU.

---

Lessons 027-030 gave you learners that work: value iteration, Q-learning,
REINFORCE and actor-critic. Every one of them was trained and graded in
the same small town, and every one was handed an environment where the
reward showed up fairly soon. Real projects break both of those
comforts, and then three questions decide whether the work is any good.

**Can the agent find something it has never seen?** If a small reward
sits next to the start and a big one sits far away, an agent that only
exploits what it knows will settle for the small one forever. **Does the
policy work anywhere else?** A policy that's perfect in the town it
trained in can be useless one street over, and you'll only find out if
you test in towns it never saw. **When are you done?** RL curves are
noisy, seeds disagree, and there's always one more run to try. You need
a rule for stopping that doesn't quietly turn your test set into a
training set.

## How to follow along

Venv active, `python` in the repo root:

```bash
python lessons/phase-3-transformers-and-reinforcement-learning/lesson-031-exploration-generalisation-and-when-to-stop/lesson.py
```

It saves `output/exploration.png`: where each exploration strategy
ends up, training against sealed test scores for five kinds of agent,
and validation curves with the points where a stopping rule called it.
Everything is seeded, so your numbers should match these closely.

## 1. Exploration: a kiosk next door, a depot far away

A new town, four rows by ten. The rider starts at S. Two cells away is a
**kiosk** (K) that pays +2 and ends the trip. Down in the far corner is
the **depot** (G), worth +10. Moves are free here; the discount
(gamma 0.95) is the only reason to hurry. Skids are 0.1.

```
  K.S.......
  ..........
  ..........
  .........G
```

```
  V*(start): head for the depot                        -> 6.04
  value of going straight to the kiosk                 -> 1.77
```

Even after ten moves of discounting, the depot is worth more than
three times the kiosk. Now train lesson 028's Q-learning for 500 trips,
twelve seeds, with six ways of choosing what to try:

- **greedy**: always take the best-looking action (ties at random).
- **eps 0.1**: lesson 028's epsilon-greedy, a random action one time in ten.
- **eps 1 -> 0.05**: start fully random and fade to 0.05 halfway through.
- **optimistic**: start every Q value at 10, the biggest prize there is,
  and then act greedily.
- **bonus 3 / bonus 10**: act greedily on Q(s, a) + c / sqrt(1 + N(s, a)),
  where N counts how often that action has been tried in that cell.

```
  greedy: final policy heads for the depot             ->   0% of seeds | depot trips   1.1 of 500 | reward/trip 1.38
  eps 0.1: final policy heads for the depot            ->   0% of seeds | depot trips   1.4 of 500 | reward/trip 1.80
  eps 1 -> 0.05: final policy heads for the depot      ->   0% of seeds | depot trips   8.4 of 500 | reward/trip 1.69
  optimistic: final policy heads for the depot         -> 100% of seeds | depot trips 486.7 of 500 | reward/trip 4.87
  bonus 3: final policy heads for the depot            ->   0% of seeds | depot trips   1.2 of 500 | reward/trip 1.85
  bonus 10: final policy heads for the depot           ->  92% of seeds | depot trips 242.9 of 500 | reward/trip 3.16
```

Three things to see.

**Random dithering doesn't find far-away things.** Epsilon-greedy and
even a run that starts completely random never settle on the depot.
A random walk from S nearly always bumps into the kiosk long before it
wanders ten cells to the far corner, and when it does reach the
depot once or twice, one lucky trip isn't enough for Q-learning to
carry the news all the way back to the start. Seed 0's epsilon-greedy
rider, arrow by arrow:

```
  K<<<^^^^^^  ^^^^^^^^^^  ^^^<^^^^^^  ^^^^^^^>vG
```

Every road leads to the kiosk. It's not a bug in the learner. From what
it has seen, the kiosk *is* the best thing in town.

**Optimism is systematic exploration.** With every Q starting at 10,
anything the rider hasn't tried looks wonderful, and anything it has
tried looks worse than it promised. So it keeps trying new things until
the promises are used up, and the only promise that survives is the
real one at the depot. All twelve seeds find it, and they earn the most
reward *during* training too (4.87 a trip), because they find out early.

**A bonus works only at the right size.** The count bonus is the same
idea made explicit, "untried is worth something", and it's the core of
the UCB family of methods you'd meet in bandits. With c = 3 the pull of the
unknown fades after a few tries in each cell and never outweighs the
kiosk's ~1.9, so it changes nothing. With c = 10, the
size of the prize you're hoping for, 11 of 12 seeds find the depot.
The bonus is a guess about how good the unknown might be. Guess too
small and it's no exploration at all.

Exploration also has a price: the bonus-10 rider earns 3.16 a trip
while it learns, well below the optimistic rider's 4.87, because it
keeps checking cells it already understands. In a simulator that's
fine. With real customers, every exploratory step is a real cost, and
that's a business decision, not a hyperparameter.

## 2. Generalisation: towns it has never seen

Now the second question. A small generator makes random 6x6 towns:
start in the bottom-left, a depot at least five steps away, six walls,
four drains, and a guaranteed safe route. Slip 0.1, -1 a move, +10 at
the depot, -10 in a drain, as in lessons 027-030. We make three
separate piles, exactly like a supervised split:

```
  towns: train / validation / test (all different)     -> 50 / 50 / 200
  example training town                                -> .H#...  #...#.  .#H..G  .#..H#  ......  S...H.
  example test town                                    -> #.##..  ....GH  ....#.  .H#.#H  ..H...  S.....
```

The score is the exact chance of reaching the depot within 50 moves,
computed from the model (which the agents never see), averaged over
towns. First, the tabular Q-learner from lesson 028, whose state is the
rider's position:

```
  table, trained on 1 town: home in 50, that town      -> 88.5%
  table, trained on 1 town: home in 50, test towns     -> 8.4%
  table, trained on 50 towns: home in 50, train        -> 9.4%
  table, trained on 50 towns: home in 50, test         -> 9.6%
```

88.5% at home and 8.4% anywhere else. The table didn't learn how to
ride; it learned *this* town's turns, the RL version of memorising the
training set. Training it on fifty towns doesn't help either: position
alone says nothing about where *this* town's depot or drains are, so
the best it can do is an average route that's wrong almost everywhere.
More data can't fix an input that doesn't carry the information.

So give the policy inputs that do travel. For each possible move, six
things a rider can see from where it stands: would I bump into a wall,
step into a drain, step onto the depot, get closer to the depot, get
further away, and how many drains border the cell I'd land in. The
policy is a softmax over a weighted sum of those six numbers, six
weights in total, trained with lesson 029's REINFORCE and a learned
baseline, one random training town per trip:

```
  features, trained on 1 town(s): home in 50, train/test -> 41.1% / 51.5% | regret on test 6.24
  features, trained on 5 town(s): home in 50, train/test -> 76.9% / 76.9% | regret on test 4.48
  features, trained on 50 town(s): home in 50, train/test -> 77.0% / 78.5% | regret on test 4.17
  for reference: best policy per test town (planner)   -> 93.0%
```

Now the train and test numbers agree, and they keep agreeing as the
training pile grows. One town is too little: the policy learns that town's quirks and
does poorly even there. Five is already most of the way. Regret
is V*(start) minus the policy's true value, averaged over test towns.
The weights read like advice you'd give a new rider:

```
     bump into wall/edge                               -> -6.75
     step into a drain                                 -> -11.91
     step onto the depot                               -> +0.85
     gets closer to depot                              -> +6.75
     gets further away                                 -> -0.01
     drains next to it                                 -> -3.49
```

Avoid drains above all, don't drive into walls, head for the depot,
and keep a cell's distance from drains when you can, because of skids.
("Step onto the depot" gets little weight because "gets closer" already
covers it.)

The gap to the planner, 78.5% against 93.0%, is the price of a
**compass instead of a map**: "closer as the crow flies" walks into
dead ends behind walls. The same limit shows up when the world changes
more than the training towns did:

```
  features (50 towns) on 10x10 towns: home in 50       -> 59.7% (planner 87.3%)
  features (50 towns) on slip-0.4 towns: home in 50    -> 47.0% (planner 59.5%)
  table (50 towns) on slip-0.4 towns: home in 50       -> 10.4%
```

The feature policy runs in towns of a size it has never seen, which
the table can't even represent, but bigger towns have more walls to get
stuck behind. On icy roads even the planner only gets 59.5%; the
features keep most of that.

That's the whole generalisation story in RL, and it's the same one
you know from supervised learning. **Test in environments the agent
never trained in.** A score in the training town is a training score.
**Vary the training environments** (different layouts, slips,
sizes: people call it domain randomisation). And above all, **the
representation decides what can transfer**: exercise 5 adds one more
feature and closes most of the gap.

## 3. When to stop

The third question. Train the feature policy with eight seeds for 3,000
trips each, and every 150 trips grade it on the 50 validation towns:

```
  after   150 trips: validation home in 50             -> mean 54.5% | worst seed 47.2% | best 60.3%
  after   600 trips: validation home in 50             -> mean 61.8% | worst seed 51.3% | best 72.5%
  after 1,500 trips: validation home in 50             -> mean 68.6% | worst seed 58.6% | best 71.1%
  after 3,000 trips: validation home in 50             -> mean 70.3% | worst seed 69.1% | best 71.1%
```

(Validation and test towns are different piles, and the validation
pile happens to be a bit harder. Compare within a pile, not across.)
Look at the right-hand plot: the seeds wander about for a while, then
crowd together around 70%. That's what done looks like, not one curve
flattening, but **every seed arriving at the same place**.

### A stopping rule you decide in advance

"Stop when it looks flat" is how experiments run for ever. Write the
rule down first. Ours: check validation every 150 trips, and stop once
four checks in a row fail to beat the best so far by half a point. Keep
the best checkpoint.

```
  rule: stop after 4 checks without +0.5 points        -> (validation towns only)
     trips used per seed                               -> 1,950, 2,100, 1,200, 2,550, 1,350, 1,650, 1,050, 1,050
     compute saved against 3,000 trips                 -> 46%
     test: checkpoint the rule kept | the last one     -> 78.0% | 78.1%
```

Almost half the compute saved, for a tenth of a point on test. This is
early stopping from the first course, and it works for the same reason:
past the plateau, extra training mostly moves you around inside the
noise.

### Don't choose with the test

Here's the tempting shortcut: keep a small test set (20 towns), score
every checkpoint on it, report the best. Then grade the very same
checkpoints on 200 fresh towns nobody has looked at:

```
  peeking: best checkpoint on 20 test towns, its score -> 76.9%
     the same checkpoints on 200 fresh towns           -> 73.1%
     validation's choice on 200 fresh towns            -> 72.8%
     last checkpoint on 200 fresh towns                -> 72.8%
```

The peeked number is almost four points too high, and the checkpoints
it chose aren't actually better than validation's choice or just the
last one: 73.1% against 72.8%, inside the noise. Picking the maximum
of twenty noisy scores rewards luck (lesson 020's winner's curse).
The fresh towns also happen to be harder than the test set, 72.8%
against 78.1% for the same final policies, which is a reminder that
even 200 towns is a sample.

### How many seeds?

Seeds aren't a formality. Here's the test score with a 95% interval
for the mean (a t interval: with only a handful of runs, a bootstrap
is too confident):

```
  test after 600 trips, 3 seeds: mean, 95% interval    -> 71.1% [53.6%, 88.6%]
  test after 600 trips, 8 seeds: mean, 95% interval    -> 70.5% [64.9%, 76.1%]
  test after 3,000 trips, 3 seeds: mean, 95% interval  -> 77.9% [76.3%, 79.4%]
  test after 3,000 trips, 8 seeds: mean, 95% interval  -> 78.1% [77.5%, 78.7%]
```

Mid-training, three seeds can't tell 55% from 88%. After convergence,
three seeds give an interval about three points wide. So the number of seeds
you need depends on how far from settled you are, and one seed is
never enough to claim one method beats another. A practical habit:
run three, look at the spread, and add more only if the comparison you
care about sits inside it.

### Evaluation noise

Real projects don't have the model, so they estimate "home within 50"
by running trips. Two kinds of luck creep in: which trips, and which
towns.

```
  10 towns x 10 trips: exact | 5 estimates             -> 78.4% | 81.0% 78.0% 77.0% 82.0% 75.0%
  50 towns x 20 trips: exact | 5 estimates             -> 75.8% | 75.8% 74.8% 75.3% 76.8% 74.2%
  200 towns x 20 trips: exact | 5 estimates            -> 78.5% | 78.7% 78.4% 78.6% 78.8% 78.6%
```

A hundred trips swing by seven points, plenty to "see" an improvement
that isn't there. Notice too that the exact score on the first 50 test
towns is 75.8%, against 78.5% on all 200: re-running trips shrinks the
trip noise, but only more *towns* shrinks the town noise. Size your
evaluation for the smallest difference you care about, before you
start comparing.

### So when do you stop?

Stop the **run** when the rule you wrote in advance says the
validation score has plateaued. Stop the **project** when one of these
is true:

| Stop because | How you know |
|--------------|--------------|
| It's good enough for the decision | It beats the baseline you agreed on by a margin bigger than the seed and evaluation noise |
| It has plateaued | Seeds agree and the validation rule has fired; more training only moves you inside the noise |
| The budget is spent | You set it in advance: trips, compute hours, or calendar days |
| The bottleneck isn't training | Train and test agree but both are short of the planner: change inputs or the reward, not the run length |
| The test has been used | You've opened it once. New ideas need new test environments |

The fourth row is the one this lesson's numbers point at. The feature
policy plateaus at 78% because it has a compass and no map. Another
10,000 trips won't change that; a better input will.

## What to remember

- **Dithering (epsilon-greedy) doesn't explore far.** It found the
  nearby kiosk and stayed there. **Optimistic starts** and **count
  bonuses** explore systematically, and a bonus has to be as big as
  the prize you hope to find.
- Exploration **costs reward while you learn**. In real systems that's
  a business choice.
- **Test in environments the agent never trained in.** A tabular agent
  scored 88.5% at home and 8.4% elsewhere.
- **Inputs decide what transfers.** Position alone can't generalise; six
  local features did (78.5% on sealed towns, train and test agreeing).
- **Write the stopping rule first**, select checkpoints on validation,
  and **open the test once**. Peeking added almost four points of
  fiction.
- **Run several seeds**, report an interval, and size evaluations for
  the difference you care about.

## What to do now

1. Run `lesson.py` and look at `output/exploration.png`.
2. Do the exercises in [`exercises.md`](exercises.md).
3. Next: lesson 032, **Mini-project: a small agent or a small
   Transformer**, closes phase 3. You'll train one, evaluate it with
   everything from this lesson, and write it up.
