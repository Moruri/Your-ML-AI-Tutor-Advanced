# Lesson 041 - Where agent loops break

**Phase 4 - LLM internals, fine-tuning, agents and advanced RAG** | Week 4, Day 5 | Friday 2026-12-11

> **Goal:** Reproduce a tool typo, an infinite loop and a hallucinated
> argument, and add the guards that catch them.

Time: about 75 minutes to read and run, plus the exercises. Needs only
the standard library, `numpy` and `matplotlib`, downloads nothing,
calls no online service, and the script runs in a couple of seconds on
a laptop CPU.

---

Lesson 040 built the loop the careful way: contracts on every tool,
arguments checked before anything runs, errors handed back to the model
instead of crashing, side effects off unless you switch them on, a step
budget, and a log line for every call. It scored 10 out of 10. It also
had an easy life, because its stand-in model behaved.

Real models misbehave in a handful of ways that come up again and again.
They misspell a tool name and keep misspelling it. They send the same
call twice, or twenty times. And they make up an argument: a number
"from memory" instead of looking it up, a value that passes every type
check and is still wrong. Today we make our model do all three on
purpose, watch which ones the careful loop lets through, and add one
guard for each. Then we measure, because a guard you haven't measured
is a guard you're only hoping works.

## How to follow along

Venv active, `python` in the repo root:

```bash
python lessons/phase-4-llm-internals-agents-and-rag/lesson-041-where-agent-loops-break/lesson.py
```

It saves `output/loop_log.jsonl` (every reply and call from section 3)
and `output/loops.png`. Everything is seeded, so your numbers should
match these.

**How the faults are made.** As in lesson 040, no real model is called.
The well-behaved stand-in knows a plan for each question and finds its
place in the plan by counting the tool results it has seen. A wrapper,
`FaultyModel`, makes it misbehave in three documented ways:

- **typo**: it misspells a tool name (`calculater`, `city_fact`) and
  keeps its own spelling on retry, unless the error hands it the right
  one.
- **repeat**: it re-sends the call it just made instead of moving on,
  as if it lost track or didn't trust the result.
- **invent**: instead of calling a lookup tool, it supplies a value
  from "memory" (stale, rounded to two figures) and carries on as if
  it had looked it up.

`FaultyModel("typo")` forces one fault at the first chance;
`FaultyModel(p=0.2, seed=...)` fires a random one at each step with
probability 0.2. Every failure in this lesson is reproducible, which is
the whole point: you can't fix what you can't make happen again.

## 1. Three ways a loop breaks

First, lesson 040's loop, unchanged.

**A typo it won't let go of.**

```
    [1] model: CALL {"tool": "calculater", "args": {"expression": "17.5 / 100 * 2340"}}
        tool -> {"error": "no tool called 'calculater'; available: ['calculator', 'city_facts', 'days_between', 'exchange_rate', 'save_note']"}
    [2] model: CALL {"tool": "calculater", "args": {"expression": "17.5 / 100 * 2340"}}
        ...
    [4] model: CALL {"tool": "calculater", "args": {"expression": "17.5 / 100 * 2340"}}
        stopped: step budget used up
  answer                                                 -> None
```

The loop did its job: nothing crashed, the error went back, the budget
stopped it. But the run is lost, and every step after the first was
wasted. The error *listed* the right name, and the model didn't connect
"calculater" with "calculator". Small models do exactly this; large
ones do it less, but on unfamiliar or similar-looking tool names, they
do it too.

**A repeated call, with side effects switched on.** "Please save a
note: buy airtime", run with `allow_side_effects=True`, and a model
that keeps re-sending its call:

```
  answer                                                 -> None
  save_note calls actually run / lines in notes.txt      -> 8 / 8
```

The step budget stopped it, after **eight** notes. For a note that's
annoying. For "send this email" or "pay this invoice" it's the bug
people write incident reports about. The budget is a ceiling on how bad
a loop can get, not a defence against loops.

**A number it made up.** The laptop question needs the pound's rate.
This time the model doesn't ask; it "remembers" 150:

```
    [1] model: CALL {"tool": "calculator", "args": {"expression": "899 * (1 + 16 / 100) * 150.0"}}
        tool -> {"result": 156426.0}
    [2] model: ANSWER 156,426.00 KES
  answer / truth                                         -> 156,426.00 KES  /  180,828.46 KES
```

This is the worst of the three, because **every check passed**. The
tool exists, the argument is a string, the expression is valid
arithmetic, the calculator computed it exactly. The answer is 13.5% off
and delivered in the same tone as a right one. Lesson 040's
`check_args` checks the *shape* of an argument. Nothing checked where
the number *came from*.

## 2. Four guards

`run_agent(..., guards=True)` adds four checks to the same loop. Each
is a few lines.

1. **Names: "did you mean".** If the tool name is unknown but close to
   a real one (`difflib.get_close_matches`, cutoff 0.75), the error
   names it. Not a list to search, one suggestion.
2. **Repeats: never run the same call twice.** Every call is keyed by
   its tool and exact arguments. An identical call isn't run again; the
   model is told it already has the result, and where.
3. **Provenance: every number needs a source.** Each number in a
   calculator expression, and in the final answer, must appear in the
   question or in an earlier tool result (within 0.5%, for rounding),
   or be one of a tiny allow-list (1 and 100, for percentages).
4. **A streak cap.** Three errors in a row and the run stops, with the
   reason logged.

The same three runs:

```
  a) typo
    [1] model: CALL {"tool": "calculater", "args": {"expression": "17.5 / 100 * 2340"}}
        tool -> {"error": "no tool called 'calculater'; did you mean 'calculator'?"}
    [2] model: CALL {"tool": "calculator", "args": {"expression": "17.5 / 100 * 2340"}}
        tool -> {"result": 409.5}
    [3] model: ANSWER 409.50
  b) repeat, side effects on
    [1] model: CALL {"tool": "save_note", "args": {"text": "buy airtime"}}
        tool -> {"result": "saved"}
    [2] model: CALL {"tool": "save_note", "args": {"text": "buy airtime"}}
        tool -> {"error": "repeat: you made this exact call at step 1; its result is above. Use it instead of calling again."}
    [3] ...the same...
    [4] ...the same...
        stopped: three errors in a row
  save_note calls actually run / lines in notes.txt      -> 1 / 1
  c) invented number
    [1] model: CALL {"tool": "calculator", "args": {"expression": "899 * (1 + 16 / 100) * 150.0"}}
        tool -> {"error": "150 isn't in the question and no tool returned it; look it up with a tool instead of supplying it"}
    [2] model: CALL {"tool": "exchange_rate", "args": {"currency": "GBP"}}
        tool -> {"result": 173.4}
    [3] model: CALL {"tool": "calculator", "args": {"expression": "899 * (1 + 16 / 100) * 173.4"}}
        tool -> {"result": 180828.456}
    [4] model: ANSWER 180,828.46 KES
```

The typo costs one step instead of the run. The note is written
**once**, however many times the model asks, and the run stops after
three refused repeats instead of eight. (It returns no answer, which is
honest: the model never said it was done. The note *was* saved, and
the log says so.) The invented 150 is refused before it touches
anything, the model looks the rate up, and the answer is right.

Notice what makes guards 1 and 3 work: the error tells the model **what
would be accepted**. Lesson 040 found the same thing with currency
codes. A guard that only says "no" turns a wrong answer into a lost
one; a guard that says "no, do this instead" turns it into a right one.

There's a quieter repeat failure too, and it's the reason repeats
deserve a guard of their own rather than just the step budget.
Here the model re-sends its first call twice, then carries on normally:

```
  d) the repeat that doesn't stop the run, but corrupts it
  plain loop / guarded loop                              -> 1,850 metres  /  1,800 metres
```

With the plain loop, the conversation now holds Nakuru's elevation
three times. The model finds its place by counting results, decides it
has everything it needs, and answers with the wrong one. Nothing
crashed, the budget wasn't touched, and the answer is wrong. A real
model rereading a long conversation full of duplicate results gets
confused in just this way. The guard never puts a duplicate in the
conversation, so there's nothing to miscount.

And one honest miss, so you don't leave thinking the problem is solved:

```
  e) a made-up argument no guard can see
  plain loop / guarded loop                              -> -637,659 metres  /  -637,659 metres
```

The model asked `city_facts` for **population** when it meant
elevation. Real tool, valid arguments, real numbers with a real source,
and the wrong question. No check on the loop can know what the model
*meant*. This is why lesson 043 evaluates answers against known-good
ones, and why the log matters: a person reading this run spots it in
seconds.

## 3. Fault injection, one fault at a time

Three demos aren't evidence. So each fault is forced once per run on
all ten questions from lesson 040 (eight answerable, plus Eldoret's
population, which no tool has, and a note while side effects are off,
both of which the right answer is to decline). Each run is graded
**correct**, **stopped** (no answer, or an honest "I couldn't"), or
**wrong** (a confident answer that isn't right). The last column counts
tool calls that actually ran.

```
    fault    loop     correct stopped wrong tool runs
    none     plain         10       0     0        17
    none     guarded       10       0     0        17
    typo     plain          0      10     0         0
    typo     guarded       10       0     0        17
    repeat   plain          4       0     6        24
    repeat   guarded       10       0     0        17
    invent   plain          3       0     7        11
    invent   guarded       10       0     0        17
  Eldoret, plain loop, invent fault                      -> ANSWER 500,000
```

Read the rows in pairs.

- **none**: the guards cost nothing on a clean run. Same answers, same
  17 calls, **no false alarms**. Check this first with any new guard;
  one that refuses good calls will be switched off by the first person
  it annoys.
- **typo**: the plain loop loses every run but never lies. Typos are
  the *safest* failure, because they fail loudly.
- **repeat**: six of ten wrong in the plain loop, the miscounting from
  2d, and 24 calls run instead of 17. The four it got right are the two
  one-step questions (where every duplicate is the same right number)
  and the two that never got a result to repeat.
- **invent**: seven wrong, and look at Eldoret. The tool has no data on
  it, and in lesson 040 the model said so. This time it never asked: it
  "remembered" 500,000, and the plain loop passed that straight to the
  user. The guarded loop caught it at the **answer** check, because no
  tool had returned 500,000; the model then asked, got "no data", and
  declined, which is correct.

Which guards fired, across all the guarded runs:

```
    repeat                                               -> 16
    name (did you mean)                                  -> 10
    other (tool or side effect)                          -> 8
    provenance, argument                                 -> 6
    provenance, answer                                   -> 1
```

("Other" is the ordinary errors from lesson 040: Eldoret's "no data"
and the note while side effects are off, which are correct refusals.)

## 4. Faults at random

Real failures don't arrive one per run at a convenient moment. So now
**every step** can go wrong, with probability p, as a randomly chosen
fault; 30 seeds times 10 questions per value of p, the plain and the
guarded loop on the same seeds.

```
       p     plain: correct / wrong     guarded: correct / wrong   steps plain / guarded
     0.0                100% /   0%                  100% /   0%   2.90 / 2.90
     0.1                 89% /   5%                  100% /   0%   3.24 / 3.11
     0.2                 79% /   9%                   99% /   0%   3.55 / 3.28
     0.3                 68% /  13%                   98% /   0%   3.88 / 3.46
     0.4                 60% /  16%                   96% /   0%   4.11 / 3.65
     0.5                 50% /  20%                   96% /   0%   4.42 / 3.88
```

![correct, stopped and wrong per fault; correct and wrong rates against p](output/loops.png)

Two things to take from this, and one to be careful about.

**The wrong-answer rate is the number to watch**, and without guards it
climbs steadily: one run in five confidently wrong at p = 0.5. With
guards it stays at zero, and what failures remain are *stopped* runs,
which a caller can retry or hand to a person.

**Guards also save steps**, which surprises people. A fault caught
early costs one step; a fault left alone wanders on until the budget,
or repeats calls that each cost money. At p = 0.3 the guarded loop
averages 3.46 replies per run against 3.88.

**Be careful with the zero.** These faults are the three we designed
the guards for, so a perfect score here mostly shows the guards do what
they claim. Run 2e is the reminder: a fault of a *different kind*
walks straight through. Real models have more kinds than three. Treat
this as a test suite for your loop (every guard you add should come
with a fault that proves it fires) rather than as a measure of how safe
your agent is. That measurement needs real model outputs and a proper
evaluation, which is lesson 043.

## What to remember

- Three failures recur: a **tool-name typo** the model won't let go
  of, **repeated calls**, and **made-up arguments** that pass every
  type check. The third is the dangerous one, because nothing fails.
- **"Did you mean"** beats a list. An error that says what *would* be
  accepted turns a lost run into a recovered one.
- **Never run the same call twice.** Key calls by tool and arguments.
  It prevents duplicate side effects and keeps duplicate results out of
  the conversation, where they quietly corrupt later steps.
- **Every number needs a source**: the question or a tool result.
  Check calculator arguments *and* the final answer. Watch for false
  alarms on clean runs.
- Cap **errors in a row** as well as total steps. A budget limits the
  damage; it doesn't prevent it.
- Make failures **reproducible** with fault injection, and measure the
  wrong-answer rate, not just accuracy. Guards turn wrong answers into
  stopped ones. They can't catch an argument that's valid and simply
  not what the model meant.

## What to do now

1. Run `lesson.py`, look at `output/loops.png`, and find one guarded
   run in `output/loop_log.jsonl` where a guard fired and the model
   recovered.
2. Do the exercises in [`exercises.md`](exercises.md).
3. Next: lesson 042, **Advanced RAG: chunking, hybrid retrieval and
   reranking**. Agents fetch facts with tools; retrieval fetches them
   from documents. We'll chunk a small document set, combine keyword
   and embedding search, rerank the hits, and watch naive RAG fail on
   a question it should have answered.
