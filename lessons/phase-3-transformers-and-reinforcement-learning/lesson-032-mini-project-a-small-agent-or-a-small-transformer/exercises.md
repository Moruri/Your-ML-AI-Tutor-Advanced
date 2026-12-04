# Lesson 032 - Exercises

Two quick checks, two hands-on experiments, an optional one, and the
deliverable: your own track, end to end.

Activate your venv. For the hands-on tasks, copy `lesson.py` somewhere
of your own and edit the copy. From the repo root:

```bash
mkdir -p my_work_032
cp lessons/phase-3-transformers-and-reinforcement-learning/lesson-032-mini-project-a-small-agent-or-a-small-transformer/lesson.py my_work_032/
cd my_work_032
python lesson.py
```

A full run takes about half a minute. The useful pieces:
`day(x, d, level, demand)` is one day at the depot,
`run_policy(policy, streams)` scores a policy table on simulated years,
`build_model(lam)` and `plan(...)` give the best policy for given
demand rates, and `s_S_rule(s, S)` builds the textbook rule.

---

## 1. Spot the cheat

Each of these evaluations has a flaw. Name it, and say which way it
biases the result.

a) The agent is scored on the same simulated demand it was trained on.
b) The (s, S) rule is tuned by grid search on the 20 test years, then
   scored on them.
c) The agent is scored on one set of 20 years and the (s, S) rule on
   another 20, and the means are compared.
d) Five agents are trained with different seeds; the report gives the
   best one's test score.

<details>
<summary>Check yourself</summary>

a) **Training data as test.** The agent may have fitted that exact
sequence of busy and quiet days. Biased in the agent's favour. (It's
the RL version of scoring on the training set, lesson 031 section 2.)

b) **Tuning on the test.** The best of 210 (s, S) pairs on those
years includes luck that won't repeat. Biased in the rule's favour.
The test is also used up.

c) **Not paired.** Not biased, but far noisier. Years vary by about
0.44 a day on their own, which hides a 0.11 difference. Same years for
both, and compare year by year.

d) **Winner's curse across seeds** (lesson 020). Biased in the agent's
favour. Report all seeds, or their mean and spread.

</details>

## 2. Why pairing works

Two policies' yearly profits each vary with a standard deviation of
0.44 a day across years. On the same years, their profits move
together, with correlation 0.97.

a) What's the standard deviation of the *difference*, year by year?
   (Var(A - B) = Var(A) + Var(B) - 2 Cov(A, B).)
b) With 20 years, what's the standard error of the mean difference if
   you pair? If you use 20 different years for each?

<details>
<summary>Check yourself</summary>

a) Var = 0.44^2 + 0.44^2 - 2 x 0.97 x 0.44^2 = 2 x 0.1936 x 0.03
= 0.0116, so the standard deviation is **about 0.11**.

b) Paired: 0.11 / sqrt(20) = **0.024**. Unpaired: each mean has
standard error 0.44 / sqrt(20) = 0.098, and the difference
sqrt(2) x 0.098 = **0.139**, almost six times larger. You'd need about
thirty times as many years to get the same precision without pairing.
Same customers for every policy is free precision.

</details>

## 3. Hands-on: what if deliveries were free?

The (s, S) rule beat "order up to S" by saving delivery fees. Set
`DELIVERY = 0.0` at the top of your copy and rerun sections 1-2 (you
can stop the script after the validation table).

**Predict:** which tuned rule wins now, and by how much? How far is the
planner ahead?

<details>
<summary>Check yourself</summary>

You should see, on validation:

```
top up to 15 every night 21.19
order-up-to 14 (tuned)   21.28
(s, S) = (11, 14) (tuned) 21.29
planner                  22.45
```

With no fee there's no reason to skip a delivery, so the tuned (s, S)
becomes almost the same as "order up to 14" (it only skips ordering
at 12 or 13), and they tie. The structure of the right answer comes
from the costs. The planner is still 1.17 a day ahead, because the
weekday pattern matters whatever the fee. Change the economics and
your baselines have to change with them.

</details>

## 4. Hands-on: plan from data instead of learning

The agent needed 300,000 simulated days. What if we estimate weekday
demand from history and hand it to the planner? Add this at the end of
your copy:

```python
for weeks in [52, 13]:
    hist = demand_streams(1, seed=99)[0][: weeks * 7]
    lam_hat = np.array([hist[d::7].mean() for d in range(7)])
    pol = plan(*build_model(lam_hat))
    print(weeks, np.round(lam_hat, 2), round(run_policy(pol, VALID)[0].mean(), 2))
```

**Predict:** with 13 weeks of history, will it beat the agent's 17.10
on validation? The perfect-knowledge planner's 17.75?

<details>
<summary>Check yourself</summary>

```
52 [ 6.63  6.13  6.87  7.37  9.4  12.96 11.37] 17.7
13 [ 6.69  6.31  8.31  7.23  9.54 13.54 13.38] 17.65
```

Thirteen weeks of history, 91 days, and the planner gets **17.65**,
within 0.10 of perfect knowledge and well ahead of the agent that
needed over 800 years of practice. The estimated rates are off
(Wednesday 8.31 instead of 7, Sunday 13.38 instead of 11), but the
profit curve is flat near the optimum, so small errors in the rates
cost little.

This is **model-based** control: learn the parts of the world you can
estimate (demand), and plan with the parts you know (prices, costs,
how stock works). When most of the problem is known, learning it all
from scratch by trial and error is the expensive way round. It's
lesson 030's "you know the dynamics: plan" row, made concrete.

</details>

## 5. Optional: sales are not demand

Exercise 4 cheated slightly: it used true demand. A real depot only
sees **sales**, and on days it ran out, sales are less than demand.
Simulate what the manager would have recorded under "top up to 15",
and again under a stingier "top up to 10", and plan from sales.

```python
def sales_record(hist, level):
    x, sales = 10, []
    for t, dem in enumerate(hist):
        y = max(x, level)
        sales.append(min(y, dem))
        x = y - min(y, dem)
    return np.array(sales)

hist = demand_streams(1, seed=99)[0][: 13 * 7]
for level in [15, 10]:
    sales = sales_record(hist, level)
    lam_s = np.array([sales[d::7].mean() for d in range(7)])
    print(level, f"sold out {np.mean(sales < hist):.0%}", np.round(lam_s, 2),
          round(run_policy(plan(*build_model(lam_s)), VALID)[0].mean(), 2))
```

<details>
<summary>Check yourself</summary>

```
15 sold out 8% [ 6.69  6.31  8.31  7.23  9.54 12.92 12.62] 17.66
10 sold out 33% [6.69 6.15 7.77 7.23 8.69 9.92 9.77] 17.29
```

Under "top up to 15" the depot sold out on 8% of days; Saturday and
Sunday look a little quieter than they were, and it barely matters
(17.66). Under "top up to 10" it sold out on a third of days, the
weekend looks like 10 swaps instead of 13, and the plan built on it
under-orders exactly when it matters most: 17.29, a loss of 0.36 a
day against planning from true demand.

Censored data is the logging-policy problem from phase 1 in another
coat: what you recorded depends on what you did. The fixes are the
usual ones: model the censoring (a sold-out day tells you demand was
*at least* the stock), or deliberately over-stock a few days to see
the true demand.

</details>

## 6. The deliverable: your own track

Pick one and do it end to end, then write one screen for a named
reader.

**Track A, extended:** the weekday (s, S) rule. Tune separate (s, S)
pairs for each weekday on validation (coordinate search: one day at a
time, a few passes), compare it with the single rule and the planner
on **new** simulated years (the sealed test from the lesson is used),
paired, with intervals, and stress it with demand +30%. Does it get
most of the planner's 0.80?

**Track A, your way:** change the problem (a second product, a
delivery that takes two days, battery capacity that grows), build the
strongest classical rule you can, train the agent, and report which
wins and at what cost.

**Track B:** the sorting Transformer from section 7 of the README:
whole-string accuracy on the test, against the baselines, then the
generalisation tests (unseen lengths, long runs of one digit) and
the cost.

Whichever you pick, check it against "How your write-up will be
judged" in the README before you call it done, and use lesson 031's
rules for stopping: decide the budget and the stopping rule first.
