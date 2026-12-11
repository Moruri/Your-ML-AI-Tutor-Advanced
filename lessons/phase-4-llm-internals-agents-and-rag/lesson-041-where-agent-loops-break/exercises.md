# Lesson 041 - Exercises

Three quick checks, two hands-on experiments, and an optional puzzle.
Predict first, then run.

Activate your venv. For the hands-on tasks, copy `lesson.py` somewhere
of your own and edit the copy. From the repo root:

```bash
mkdir -p my_work_041
cp lessons/phase-4-llm-internals-agents-and-rag/lesson-041-where-agent-loops-break/lesson.py my_work_041/
cd my_work_041
python lesson.py
```

A full run takes a couple of seconds. The useful pieces:
`run_agent(run_id, question, model, max_steps=8, allow_side_effects,
guards, verbose)` runs the loop and returns `(answer, messages)`;
`FaultyModel(fault=None, p=0.0, seed=0, stuck_for=2)` is the
misbehaving model; `unsupported(text, question, results)` is the
provenance check; `check_args(name, args, suggest)` the contract check;
`QUESTIONS` holds each question's plan and gold answer; `grade(answer,
gold)` returns `"correct"`, `"stopped"` or `"wrong"`.

---

## 1. Count it by hand

A model is stuck for good on `save_note` (it re-sends the call after
every result, whatever comes back), side effects are on, and the step
budget is 8.

a) Plain loop: how many notes get written, and how many model replies?
b) Guarded loop: how many notes, how many replies, and why does it stop?
c) With the streak cap set to k instead of 3, how many replies before
   the guarded loop stops?

<details>
<summary>Check yourself</summary>

a) **8 notes, 8 replies.** Every reply is the same call, every call
runs, and only the budget stops it (section 1b).

b) **1 note, 4 replies.** Reply 1 runs; replies 2, 3 and 4 are refused
as repeats, which is three errors in a row (section 2b).

c) **k + 1**: one call that runs, then k refusals. The budget still
matters: if k + 1 is bigger than the budget, the budget stops it first.

</details>

---

## 2. Will the guard fire?

Say whether the guarded loop refuses each call, and with which guard.
Check your answers with `check_args(..., suggest=True)` and
`unsupported(...)` in a Python prompt.

a) `{"tool": "Calculator", "args": {"expression": "17.5 / 100 * 2340"}}`
b) `{"tool": "get_weather", "args": {"city": "Kisumu"}}`
c) For "I have 12,000 KES. How many euros is that?", after the rate
   151.8 came back: `calculator("12000 / 152")`
d) Same question: `calculator("12000 / 129.25")`, the dollar's rate,
   which no tool returned in this run.

<details>
<summary>Check yourself</summary>

a) **Refused, with a suggestion**: "did you mean 'calculator'?". Tool
names are case-sensitive in the contract, and the names are 90%
similar, well over the 0.75 cutoff.

b) **Refused, with the list** of available tools. Nothing is close to
`get_weather`, so there's no suggestion, which is right: guessing
`city_facts` would be worse than saying no.

c) **Not refused.** 152 is within 0.5% of 151.8 (the tolerance is
there so a rounded figure passes). The answer, 78.95 euros, is 0.13%
off the gold and passes grading too. Whether that's acceptable depends
on the task: for a quick estimate, fine; for an invoice, tighten the
tolerance to the precision the tool returns.

d) **Refused**: 129.25 isn't in the question and no tool returned it
*in this run*. The check is about this conversation, not about
whether the number is true somewhere. That's deliberate: a number the
model brings from elsewhere is exactly what an invented one looks like.

</details>

---

## 3. Diagnose it

Say what's most likely going on, and what you'd change.

a) After adding the provenance guard, "How many minutes is 3 hours?"
   stops being answered. The model sends `calculator("3 * 60")`.
b) An agent's bill went down after adding guards, but users complain of
   more "I couldn't do that" replies.
c) An agent sends the same email twice. Your repeat guard is on. The
   two calls in the log differ only in the `subject`: one says "Invoice",
   the other "Invoice ".
d) The log shows a run where every call succeeded and the answer is
   wrong.

<details>
<summary>Check yourself</summary>

a) A **false alarm**: 60 isn't in the question or any tool result, so
the guard refuses it. Unit constants are real knowledge the model is
right to supply. Either allow-list them (60, 24, 1000, ...), or better,
give the agent a `convert_units` tool so the number has a source. Run
your guard on clean questions every time you change it.

b) The guards are turning **wrong answers into stopped ones**, which is
what they're for, but check that they aren't also turning right ones
into stopped ones. Compare against the plain loop on the same questions
(section 3's "none" rows). If the extra refusals are on runs the plain
loop got *right*, a guard is too strict. If they were wrong before,
users are now seeing failures that used to be hidden, and that's
progress; the fix is in the model, the tools, or a retry.

c) The repeat key compares arguments **exactly**, and a trailing space
makes a different key. For side-effect tools, normalise arguments
before keying (strip, lower-case where it doesn't change meaning), or
better, use an **idempotency key** generated once per intended action,
so the email service itself rejects the second send.

d) The 2e case: a valid call to the wrong thing, or right facts
combined wrongly. No loop guard catches it. Read the calls against the
question, and add the question to an evaluation set with a known
answer (lesson 043) so the next change is tested against it.

</details>

---

## 4. Hands-on: a model that stays stuck longer

In section 3, models with the repeat fault re-send their call twice
(`stuck_for=2`) and then carry on.

1. Change section 3 so the model is `FaultyModel(fault, stuck_for=3)`.
2. Predict both "repeat" rows, then run.

<details>
<summary>What you should see</summary>

```
    repeat   plain          4       0     6        32
    repeat   guarded        2       8     0         8
```

The plain loop is no worse in its answers (the same six are wrong) but
runs 32 calls instead of 24. The guarded loop never gets a wrong
answer, but now the third repeat is the third error in a row, so it
**stops** on every question that had a result to repeat. Only Eldoret
and the note, which never get a successful result, still come out
right.

That's the streak cap trading one thing for another: a stubborn model
costs you the answer instead of costing you money or the truth. If
you see this often with a real model, the fix is upstream (a clearer
message, a reminder of what it already has, or a model that follows
instructions better), not a looser cap.

</details>

---

## 5. Hands-on: switch the guards off one at a time

Add a parameter to `run_agent` for each guard (or comment them out one
by one), and rerun section 3 with all guards on except one.

a) Predict which fault rows change for each guard you remove.
b) Which guard, removed alone, lets the most **wrong** answers through?

<details>
<summary>What you should see</summary>

```
    typo     guarded        0      10     0         0    <- without "did you mean"
    repeat   guarded        4       0     6        24    <- without the repeat guard
    invent   guarded        3       0     7        11    <- without provenance
```

- **Without "did you mean"**: the typo row goes back to 0 correct, 10
  stopped. Nothing wrong, just lost (and the streak cap now stops each
  run after three tries instead of eight).
- **Without the repeat guard**: the repeat row goes back to the plain
  loop's 6 wrong. The streak cap can't help, because a repeat that
  *runs* isn't an error.
- **Without provenance**: the invent row goes back to 7 wrong.
- **Without the streak cap**: section 3 doesn't change at all, because
  no model there is stuck for more than two repeats. Rerun section 2b
  instead: still one note, but eight replies instead of four. You pay
  in steps, not in correctness.

b) Repeat and provenance are tied at the top, and they guard different
things: one keeps duplicates out, the other keeps inventions out.
"Did you mean" and the cap never prevent a wrong answer; they prevent
lost runs and wasted steps. Know which kind of guard you're adding.

</details>

---

## 6. Optional puzzle: why not just fix the typo?

The loop knows `calculater` almost certainly means `calculator`. Why
send an error back at all, instead of quietly running the right tool?

<details>
<summary>One answer</summary>

Three reasons, in rising order of importance.

First, it hides the problem. The log shows a clean call, so nobody
learns that the tool description is confusing the model.

Second, "close" isn't "same". `save_notes` is close to `save_note`;
`delete_file` might be close to `delete_files`. Auto-correcting a call
that has side effects means running something the model never asked
for. Even for read-only tools, a near-miss can be a different tool
(`exchange_rate` versus a hypothetical `exchange_rates_history`).

Third, the model should **know** what ran. If the loop silently
substitutes, the model's picture of the conversation and the real one
diverge, which is the same kind of confusion as the repeat in 2d.

A reasonable middle ground: auto-correct only for read-only tools, only
above a high similarity, and **log it** as a correction. For anything
with side effects, always ask.

</details>
