# Lesson 032 - Mini-project: a small agent or a small Transformer

**Phase 3 - Transformers, efficient training and reinforcement learning** | Week 3, Day 6 | Friday 2026-12-04

> **Goal:** Train either a compact Transformer or a compact RL agent,
> evaluate it honestly, and write up the trade-offs.

Time: about 90 minutes to read and run, plus your own track and
write-up. Track A needs only `numpy` and `matplotlib` (the script takes
about half a minute); track B uses `torch`, as in lesson 024.

---

Phase 3 gave you two big machines. The **Transformer** (021-026):
attention, blocks, a tiny language model, and the tricks that make it
train and run on a laptop. And **reinforcement learning** (027-031):
values, Q-learning, policy gradients, actor-critic, reward design,
exploration and honest evaluation. Today you pick one and do the whole
job, the way lesson 010 and lesson 020 did: a real question, a plan
written before any results, baselines you must beat, an evaluation
that can't cheat, and a short note that ends with what to do.

The two tracks:

- **A. A small agent** (worked in full below): how many charged
  batteries should a swap depot order each evening?
- **B. A small Transformer** (starter): train lesson 024's model to
  sort a string of digits, and find out whether it learned to sort or
  learned the training set.

Read track A even if you choose B. The method is the same; only the
model changes.

## The question

The depot runs a battery-swap kiosk for e-bike riders: bring a flat
battery, leave with a charged one. Each evening the manager orders
charged batteries for the next day. Order too few and riders walk away;
order too many and they sit on the racks losing charge; every delivery
costs a fixed fee, so small daily top-ups are expensive too. Today the
manager uses a simple rule: **top up to 15 every night**. The question
from the operations lead:

> *Would a learned ordering policy make more money than our rule, and
> should we switch?*

That's a good RL-shaped question, by lesson 030's test: tonight's order
changes tomorrow night's stock (actions shape the future), costs show
up days later (delayed payoff), and there's a simulator to practise in.
It is also a classic operations problem with fifty years of theory,
which will matter.

## How to follow along

Venv active, `python` in the repo root:

```bash
python lessons/phase-3-transformers-and-reinforcement-learning/lesson-032-mini-project-a-small-agent-or-a-small-transformer/lesson.py
```

It saves `output/restock.png`: the agent's learning curves against the
baselines, sealed-test and stress-test profits for every policy, and
what each policy orders on a Friday night. Everything is seeded, so
your numbers should match these closely.

## 0. Write the plan before you look

Written before any of the numbers below were run:

1. **Metric:** mean profit per day over a year, and the share of days
   with riders turned away.
2. **Data:** a simulator. Demand each day is Poisson with a weekly
   pattern; the agent learns only by running days in it.
   **Validation:** 20 simulated years for every tuning choice.
   **Test:** 20 different years, sealed until the end.
3. **Fair comparison:** every policy faces the **same** demand in each
   year (common random numbers), so a difference is about decisions,
   not about luck with customers. Comparisons are **paired by year**.
4. **Baselines:** the manager's rule; the best single order-up-to level;
   and the textbook **(s, S) policy** ("when stock falls to s or below,
   order up to S"), tuned on validation. The agent must beat the
   strongest of these, not the weakest.
5. **Ceiling:** a planner that knows the true demand rates and solves
   the problem exactly (lesson 027's value iteration). No real depot has
   that, but it tells us how much is left on the table.
6. **Decision rule:** switch only if the agent beats the (s, S) policy
   on the sealed test by more than the uncertainty, and holds up when
   demand changes.

## 1. The depot, as a simulator

```
  mean swaps Mon..Sun                                  -> Mon 6 Tue 6 Wed 7 Thu 7 Fri 9 Sat 13 Sun 11
  price / battery cost / delivery / hold / lost        -> 5 / 2 / 6 / 0.5 / 2
  simulated years: validation / sealed test            -> 20 / 20
```

Each swap earns 5. Each battery ordered costs 2, plus 6 per delivery
however many come. A battery left on the rack overnight costs 0.5 (it
loses charge and needs topping up), and every rider turned away costs
2 in goodwill on top of the lost sale. There are 20 charging racks.

The state is **(stock tonight, tomorrow's weekday)**: 21 x 7 = 147
states. The action is an **order-up-to level** from 0 to 20; if stock
is already above it, nothing is ordered. Small enough for a table, big
enough that the right answer isn't obvious.

## 2. Baselines and the agent, chosen on validation

The agent is lesson 028's tabular Q-learning with three things from
lesson 031: an **optimistic start** (every Q set as if every day were a
sell-out), epsilon fading from 1 to 0.02 over the first half of
training, and a step size that shrinks as each state-action pair gets
visited (1 / visits^0.6). One more knob matters a lot: the agent's
**discount**. Grid-searched on validation, one seed per setting:

```
  agent: gamma 0.99, 100,000 days: validation          -> 15.60 a day
  agent: gamma 0.99, 300,000 days: validation          -> 14.82 a day
  agent: gamma 0.9, 100,000 days: validation           -> 15.84 a day
  agent: gamma 0.9, 300,000 days: validation           -> 16.19 a day
  agent: gamma 0.8, 100,000 days: validation           -> 16.43 a day
  agent: gamma 0.8, 300,000 days: validation           -> 17.10 a day
  agent: gamma 0.7, 100,000 days: validation           -> 16.56 a day
  agent: gamma 0.7, 300,000 days: validation           -> 16.57 a day
  chosen by validation                                 -> gamma 0.8, 300,000 days
```

With gamma 0.99 the agent gets **worse** with more training. Its Q
values run into the thousands (about a hundred days of future
profit), while the
choices it's trying to tell apart differ by a few units, so the noise
in a single day's demand swamps the signal and the argmax keeps
flipping. A shorter horizon is lesson 030's trade again: gamma 0.8 adds
bias (it undervalues next week) but cuts the variance enough to learn.
Stock rarely matters for more than a few days, so the bias is cheap.
Here gamma is a **training knob**, not a statement about the business;
every policy is still scored on plain profit per day.

Then every policy on the 20 validation years:

```
  agent seed 0: validation                             -> 17.10 a day
  agent seed 1: validation                             -> 16.96 a day
  agent seed 2: validation                             -> 17.07 a day
  validation: top up to 15 every night                 ->  15.19 a day | days short 5.1%
  validation: order-up-to 14 (tuned)                   ->  15.28 a day | days short 7.5%
  validation: (s, S) = (8, 19) (tuned)                 ->  16.99 a day | days short 6.8%
  validation: Q-learning agent (seed 0)                ->  17.10 a day | days short 11.9%
  validation: planner (knows the true rates)           ->  17.75 a day | days short 7.2%
```

The manager's rule is close to the best single level: topping up
every night pays the delivery fee every night. The **(s, S)** policy
fixes exactly that (order only when stock is at 8 or below, then fill
to 19) and is worth 1.80 a day more than the manager's rule. The agent
lands next to it. Three training seeds agree to within 0.14 a day.
The planner shows another 0.76 a day is available.

## 3. Is the gain real?

The agent is 0.11 a day ahead of (s, S) on validation. Is that
anything? Compare them **year by year** on the same demand:

```
  Q-learning agent (seed 0) minus (s, S)               -> +0.11 a day [-0.03, +0.24] | better in 55% of years
  planner (knows the true rates) minus (s, S)          -> +0.76 a day [+0.63, +0.89] | better in 100% of years
  same comparison, ignoring the pairing: spread        -> years vary by +-0.44 a day on their own
```

The agent's edge is **inside the noise**: the interval crosses zero
and it wins in 11 of 20 years, a coin flip. The planner's edge is real:
every single year. And notice why pairing matters: from one year to the
next, profit moves by about 0.44 a day just from demand. Compare two
policies on *different* years and that noise drowns a 0.11 difference
completely. Same years, same customers, and it's measurable.

Where does the planner's extra 0.76 come from? Look at what it orders:

```
  Fri night, stock 0..20: planner orders               -> 18 17 16 15 14 13 12 11 10 9 8 7 6 0 0 0 0 0 0 0 0
  Fri night, stock 0..20: agent (seed 0) orders        -> 20 17 15 15 16 12 13 9 12 11 8 9 0 0 0 0 4 0 0 0 0
  Mon night, stock 0..20: planner orders               -> 16 15 14 13 12 11 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
```

The planner is an (s, S) policy **per weekday**: on Friday night, before
the busy Saturday, it orders whenever stock is 12 or less and fills to
18; on Monday night only at 5 or less, up to 16. Our single (s, S)
can't change with the day; that's the whole gap. The agent has the
weekday in its state and has roughly learned the Friday rule, but with
noise: 20 at zero stock, a stray 4 at stock 16. Those noisy cells are
the ones it rarely saw:

```
  agent: states tried fewer than 50 times              -> 14% of states, stock 16 or more
  agent: share of training days in those states        -> 0.09%
```

That's lesson 031's exploration problem in a new form. Under a decent
policy you rarely have 16 batteries left at night, so the agent barely
learns what to do there. It hardly costs anything today. It will when
the world changes.

## 4. Stress test: the world moves

New flats open nearby and demand rises 30%. Nobody retrains anything
(20 new simulated years at the new rates):

```
  +30%: top up to 15 every night                       ->  21.49 a day | days short 16.8%
  +30%: order-up-to 14 (tuned)                         ->  20.83 a day | days short 21.2%
  +30%: (s, S) = (8, 19) (tuned)                       ->  23.07 a day | days short 14.0%
  +30%: Q-learning agent (seed 0)                      ->  21.98 a day | days short 27.3%
  +30%: planner (knows the true rates)                 ->  23.30 a day | days short 20.7%
  +30%: planner, re-solved for the new rates           ->  24.30 a day | days short 10.2%
  +30%: (s, S) re-tuned on 20 other +30% years         -> (10, 20) -> 23.37 a day
```

Everyone makes more money (more customers), but the agent falls from
level with (s, S) to **1.09 a day behind it**, and turns riders away on
27% of days. Its table was learned in the old world, and the new world
sends it into states it barely visited. The (s, S) rule degrades
gracefully, because "order when low, fill up" is the right *shape* of
answer whatever the rates are. Re-tuning it means two numbers and a
quick grid search. Re-training the agent means
another few hundred thousand simulated days, and a simulator that
someone has updated to the new demand.

And how many days is that? This is the agent's cost of learning, which
we've ignored so far:

```
  agent while learning: first simulated year           -> 9.76 a day
  agent while learning: final simulated year           -> 16.56 a day
```

300,000 days is **over 800 years** of depot. Run on the real kiosk, its
first year would earn 9.76 a day against 15.19 for the manager's rule.
RL only works here because we have a simulator, and the simulator is
only as good as our knowledge of demand. If we knew demand that well,
we could hand it to the planner directly (exercise 4 does exactly that,
with 13 weeks of history).

## 5. Open the sealed test, once

```
  test: top up to 15 every night                       ->  15.30 a day | days short 5.2%
  test: order-up-to 14 (tuned)                         ->  15.39 a day | days short 7.5%
  test: (s, S) = (8, 19) (tuned)                       ->  17.03 a day | days short 7.1%
  test: Q-learning agent (seed 0)                      ->  17.14 a day | days short 12.4%
  test: planner (knows the true rates)                 ->  17.83 a day | days short 7.5%
  test: Q-learning agent (seed 0) minus (s, S)         -> +0.11 a day [-0.03, +0.25]
  test: planner (knows the true rates) minus (s, S)    -> +0.80 a day [+0.70, +0.90]
  test: agent, 3 training seeds                        -> 17.14 | 17.11 | 17.16
```

The test agrees with validation almost to the cent, which is what you
hope for when the selection was done carefully and the test is the
same kind of year. The agent ties the (s, S) rule (+0.11, interval
across zero), every training seed ties it, and it turns riders away
nearly twice as often (12.4% of days against 7.1%), which the profit
number alone hides. The (s, S) rule beats the manager's rule by 1.73 a
day, about **630 a year** for one kiosk.

The test is now used. If we try the weekday (s, S) idea next, it gets
judged on new years, not these.

## 6. The write-up

> **Battery ordering: switch to a two-number rule now; don't deploy the
> learned agent.**
>
> **What we tested.** Five ordering policies on 20 simulated years
> nobody had looked at, all facing the same riders: our current rule
> (top up to 15 nightly), two tuned rules, a learned agent trained on
> 300,000 simulated days, and a perfect-knowledge planner as a ceiling.
>
> **What we found.** Ordering only when stock falls to 8, then filling
> to 19, makes **1.73 a day more** than today's rule (17.03 against
> 15.30), about 630 a year per kiosk. Riders are turned away on 7% of
> days instead of 5%. The learned agent made the same money as that
> simple rule (difference +0.11 a day, within noise), turned riders away
> nearly twice as often, and lost 1.09 a day to it when demand rose 30%.
>
> **What to do.** Switch to the (8, 19) rule now. Re-tune its two
> numbers each quarter from sales data.
>
> **What's next.** The planner shows a further **0.80 a day** from
> using different thresholds on different weekdays (stock up before
> Saturday). We'll estimate weekday demand from three months of sales
> and test a weekday rule on fresh simulated years before proposing
> it. Caveat: sales understate demand on days we ran out, so the
> estimate needs care.
>
> **What would change our mind.** If turn-aways go above 10% of days
> for a month, or demand shifts sharply, re-tune immediately.

Same rules as lessons 010 and 020: lead with the action, give the
numbers in units the reader cares about, say where it breaks, and leave
a tripwire. Note what the write-up does **not** say: "RL improved
profits". The agent was a fair attempt, honestly tuned, and it's in
the report. It lost to a fifty-year-old idea with two numbers, and
saying so clearly is the most useful thing this project produced.

## 7. Track B: a small Transformer (starter)

If you choose B, the task is: given eight digits, output them sorted.

```
  strings: train / test (no overlap)                   -> 20,000 / 2,000
  example                                              -> 82870775>02577788
  position majority: per digit | whole string          -> 33.9% | 0.1%
  bigram, given the true previous digit: per digit     -> 44.6%
  copy the input: per digit | whole string             -> 21.0% | 0.0%
```

Sorting can't be done by counting nearby characters: the first output
digit depends on *every* input digit. The baselines show it. Guessing
the most common digit for each output position gets a third of digits
right and almost no whole strings. Even a bigram that's handed the true
previous output digit only reaches 44.6%. Attention, which lets every
position look at every input digit at once, is exactly what the task
needs.

Your job, with lesson 024's `TinyLM`:

1. Format each example as `82870775>02577788\n`, train with the loss
   only on the characters after `>`, and decode greedily.
2. Report **whole-string accuracy** on the 2,000 test strings, plus
   per-digit accuracy, against the baselines above.
3. **Test generalisation**, lesson 031-style: strings of a length it
   never trained on (6 and 10 digits), and strings with long runs of
   one digit. Which break it, and why? (Think about positional
   encodings, lesson 022.)
4. Count the cost: parameters, training time on your CPU, and what
   happens with half the model or half the data.

A fair write-up might be "a 3-layer model sorts 8-digit strings
perfectly and fails completely at 10", and that's a fine result, as
long as it's measured.

## How your write-up will be judged

Whichever track you pick:

1. **A real question** from a named user, written down first.
2. **A plan before results**: metric, splits, baselines, decision rule.
3. **The strongest sensible baseline**, not just the easiest one.
   For control problems that's often a classical rule; for sequences,
   a counting model.
4. **An evaluation that can't cheat**: tuning on validation only, a
   test opened once, several seeds, paired comparisons where you can.
5. **A stress test**: a changed world (track A) or unseen lengths and
   patterns (track B).
6. **The cost**: data, compute or simulated experience needed, and what
   it would cost in the real world.
7. **One screen of write-up** that leads with the action, including
   "don't use it" if that's the answer.

## What phase 3 gave you

- **021-024:** attention from first principles, heads and positions, a
  block you can step through, and a tiny language model trained end to
  end and checked against rules it should have learned.
- **025-026:** making it practical: efficient training on a laptop,
  quantisation and distillation.
- **027-029:** what RL optimises, value methods you can debug, and
  policy gradients.
- **030-031:** actor-critic, reward hacking, exploration, generalising
  to new environments, and when to stop.
- **032:** one of them done end to end, and the honesty to report when
  a simple rule wins.

## What to do now

1. Run `lesson.py` and compare `output/restock.png` with sections 2-5.
2. Do the exercises in [`exercises.md`](exercises.md). The last one is
   your own track, end to end.
3. Phase 4 starts on Monday with lesson 033, **Tokenisers: bytes,
   subwords and what gets lost**, and lesson 034, **Sampling,
   temperature and the shape of a distribution**: looking inside the
   language models you'll fine-tune and build on next.
