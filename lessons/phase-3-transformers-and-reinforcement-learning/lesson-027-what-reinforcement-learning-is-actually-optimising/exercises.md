# Lesson 027 - Exercises

Three quick checks, two hands-on experiments, and an optional puzzle.
Predict first, then run.

Activate your venv. For the hands-on tasks, copy `lesson.py` somewhere
of your own and edit the copy. From the repo root:

```bash
mkdir -p my_work_027
cp lessons/phase-3-transformers-and-reinforcement-learning/lesson-027-what-reinforcement-learning-is-actually-optimising/lesson.py my_work_027/
cd my_work_027
python lesson.py
```

A full run takes a few seconds, so experiment freely.

---

## 1. A return by hand

A short trip earns the rewards -1, -1, +10, then ends.

a) What is its return with gamma = 0.9?
b) Compute it again backwards with G_t = r_t + gamma G_{t+1}, starting
   from G = 0 after the last reward.
c) Without computing: is the return with gamma = 0.99 bigger or
   smaller than with gamma = 0.9?

<details>
<summary>Check yourself</summary>

a) -1 + 0.9 x (-1) + 0.81 x 10 = -1 - 0.9 + 8.1 = **6.2**.

b) G_2 = 10. G_1 = -1 + 0.9 x 10 = 8. G_0 = -1 + 0.9 x 8 = 6.2. Same
answer, and this is the version every RL algorithm uses, because it
only needs the next step's value.

c) Bigger. A larger gamma shrinks the +10 less (0.98 instead of 0.81),
and that's the reward that dominates. In general a larger gamma helps
trips whose good news comes late and hurts trips whose bad news comes
late.

</details>

## 2. One Bellman backup, checked against the picture

The rider is at (2, 5), right above the depot, and pushes **down**.

a) Where can it land, with what probabilities, and what's R[s, a]?
b) `output/grid_values.png` (left panel) says V*(2, 5) = 9.2 and
   V*(2, 4) = 5.6. Check that one Bellman optimality backup with
   gamma = 0.95 gives back 9.2.

<details>
<summary>Check yourself</summary>

a) Down with 0.8, into the depot: +10. A skid right hits the edge of
the map and stays at (2, 5): -1. A skid left goes to (2, 4): -1. So
R = 0.8 x 10 + 0.2 x (-1) = **7.8**.

b) The depot is terminal, so its value is 0. Then
7.8 + 0.95 x (0.8 x 0 + 0.1 x 9.2 + 0.1 x 5.6) = 7.8 + 0.95 x 1.48 =
**9.21**. The picture is a fixed point of the backup: applying it once
more changes nothing. That's what "value iteration has converged"
means, and it's the quickest sanity check you can do on any value
table.

</details>

## 3. What if time were free?

Set gamma = 1 and the step cost to 0.

a) What return does every policy that eventually reaches the depot
   get? What about a policy that bumps into a wall for ever?
b) Why is this a bad way to say "get home safely, and soon"?
c) Section 4's sweeps shrink the error by a factor of gamma each time.
   What's the worry with gamma = 1?

<details>
<summary>Check yourself</summary>

a) Exactly +10, however long it takes. Bumping for ever gets 0: still
better than any chance of a drain.

b) Nothing in the rewards prefers fast over slow, so a policy that
takes a thousand moves ties with one that takes eleven. The lesson's
"gamma 0.99, step cost 0" setting is the near version of this: safe,
but only by a whisker interested in speed.

c) With gamma = 1 there's no guaranteed shrinking, so sweeps can be
slow or fail to converge, and if some loop gave positive reward the
values would be infinite. It works when every policy ends the trip
eventually, which is why undiscounted problems are usually written
with a fixed horizon or a guaranteed end.

</details>

## 4. Hands-on: find the breaking point

Section 5 showed that at step cost 5 the rider dives straight into the
drain. At step cost 1 it doesn't.

1. Predict the smallest step cost at which the best first move from
   the start is **right**, into the drain.
2. In your copy, loop over step costs 1, 1.5, 2, 2.5, 3, ... and print
   `ACTIONS[pi[START]]` and V*(start) for each.
3. Explain the value at the breaking point.

<details>
<summary>Check yourself</summary>

The switch happens between 2 and 2.5. At cost 2, V*(start) is -9.86:
the best honest trip is already only slightly better than -10. At 2.5
the first move is right, and V*(start) is -10.46, a little worse than
-10 because a skid can keep the rider on the road for another move.

The break-even comes from comparing -10 now with the best trip home:
about seven moves at a few units each, plus a discounted +10, minus
the drain risk on the way. Once that sum drops below -10, a sure -10
wins. The lesson isn't the exact number; it's that **a small change to
one reward can flip the behaviour completely**, with no warning from
the solver.

</details>

## 5. Hands-on: buy the safe route

You'd like the rider to use the top road at gamma 0.95 and step cost 1.
Don't touch gamma or the step cost: change only the drain's reward.

1. Make `arrival_reward` read the drain penalty from a variable, and
   try -15, -20, -30, -50, -100.
2. For each, print the policy picture and V*(start).
3. When does the rider switch to the top road from (2, 0)? What does it
   do at the start for very large penalties?

<details>
<summary>Check yourself</summary>

At -15 the best policy already goes up from (2, 0) to the top road;
-10 was simply too cheap. As the penalty grows, more cells near the
drains turn their arrows away from them, and from about -50 the first
move at the start becomes **left**: shove the wall until a skid takes
you up, rather than risk the 10% skid into the first drain.

Notice what you did: you didn't tell the agent "use the top road". You
changed how much a drain hurts, and the route followed. That's reward
design, and it cuts both ways: any number you write, the agent will
take literally.

</details>

## 6. Optional puzzle: is 43% a bug?

The default best policy ends in a drain 43% of the time.

a) Is the solver wrong? Is the policy wrong?
b) Your manager reads "43% of riders crash" and says the model is
   broken. What do you tell them?
c) Name two different ways to reduce crashes, and say what each one
   changes in the MDP.

<details>
<summary>Check yourself</summary>

a) Neither. Value iteration found the policy with the highest expected
discounted return, and section 4 confirmed the numbers three ways. It
is the right answer **to the question we asked**.

b) That the agent did exactly what the rewards said: a drain costs the
same as ten moves, and at gamma 0.95 ten moves is a lot. If a crash is
much worse than that in reality, the rewards are wrong, not the
solver. The useful conversation is about what a crash really costs.

c) Change the **rewards** (a bigger drain penalty, exercise 5), the
**discount** (a larger gamma makes the long, safe route cheaper), or
the **dynamics** (fix the road: less slip, as in section 5). A fourth
option is a **constraint**: maximise return subject to a crash rate
below some limit, which is a different, harder problem than plain RL,
but often the honest one.

</details>
