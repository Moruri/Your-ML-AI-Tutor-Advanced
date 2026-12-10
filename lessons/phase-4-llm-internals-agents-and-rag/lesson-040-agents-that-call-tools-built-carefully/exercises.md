# Lesson 040 - Exercises

Three quick checks, two hands-on experiments, and an optional puzzle.
Predict first, then run.

Activate your venv. For the hands-on tasks, copy `lesson.py` somewhere
of your own and edit the copy. From the repo root:

```bash
mkdir -p my_work_040
cp lessons/phase-4-llm-internals-agents-and-rag/lesson-040-agents-that-call-tools-built-carefully/lesson.py my_work_040/
cd my_work_040
python lesson.py
```

A full run takes about a second. The useful pieces: `TOOLS` holds each
tool's function and contract, `check_args(name, args)` validates a call,
`run_agent(run_id, question, model, max_steps, allow_side_effects,
verbose)` runs the loop and returns `(answer, messages)`,
`StandInModel()` is the stand-in model, `QUESTIONS` pairs each question
with its gold answer, and every event ends up in `LOG` and in
`output/agent_log.jsonl`.

---

## 1. Count it by hand

The question "What is the combined population of Nairobi and Mombasa?"
needs two `city_facts` calls and one `calculator` call.

a) How many times is the model asked for a reply?
b) How many messages are in the conversation at the end?
c) In general, for a run with c tool calls that ends with an answer,
   how many model replies and how many messages? Why does this matter
   for a real model?

<details>
<summary>Check yourself</summary>

a) **4**: three replies that are calls, one that's the answer.

b) **8**: 1 user message, 4 model replies, 3 tool results. (Section 2's
run also had 8, with one of its three calls being the failed "euros".)

c) **c + 1** model replies and **2c + 2** messages. With a real model
you usually send the **whole conversation** every time you ask, so the
tokens you pay for grow roughly with the square of the number of steps:
reply 1 reads 1 message, reply 4 reads 7. Long agent runs get expensive
fast, and lesson 036's context window is a hard ceiling. That's one more
reason for a step budget.

</details>

---

## 2. Which tools need the switch?

For each tool, say whether it should carry the side-effect flag, and
whether you'd want a person to confirm each call.

a) `search_docs(query)` over your company's documentation
b) `send_sms(phone, text)`
c) `get_balance(account)`
d) `transfer_money(from, to, amount)`
e) `create_calendar_event(title, start, end)`
f) `run_python(code)`

<details>
<summary>Check yourself</summary>

a) **No flag.** It only reads. (Still worth logging: what was searched
for can be sensitive.)

b) **Flag, and confirm.** It can't be undone and it reaches another
person.

c) **No flag**, but it reads private data, so who may call it matters
even though it changes nothing.

d) **Flag, and always confirm**, with the amount and recipient shown to
a person exactly as they'll be sent. This is the textbook case.

e) **Flag.** Confirmation depends on the product; it's reversible
(delete the event) but it can invite other people.

f) **Flag, and much more.** This is `eval` with a different name. If
you need it, run it in a sandbox with no network, no access to your
files and a time limit. Our calculator shows the better habit: offer
the narrow thing the model needs, not a general one.

</details>

---

## 3. Diagnose it

Say what's most likely going on, and what you'd check or change.

a) An agent crashes halfway through a task with `KeyError: 'amount'`
   inside a tool.
b) An agent gives a wrong total. You need to know whether the model
   reasoned badly or a tool returned bad data.
c) The monthly bill for an agent doubled. The answers look the same.
d) A user got the same email from the agent twice.

<details>
<summary>Check yourself</summary>

a) The call **wasn't checked against the contract** before it ran, and
the tool's exception **wasn't caught**. Validate arguments first (as
`check_args` does) and turn any tool error into a message for the
model, so it can fix the call or say it can't.

b) **Read the log.** Find the run, then each tool call with its exact
arguments and result. If the tool results are right and the answer
isn't, it's the model; if a result is wrong, it's the tool or its data.
Without a per-call log you can only guess.

c) **Steps per run went up.** Count model replies per run in the log
and look at the longest runs: a new tool description that confuses the
model, a tool that started failing so the model retries, or a loop
going round in circles. (Exercise 1: cost grows faster than the step
count.)

d) A side-effect tool was **called twice**: the model retried after a
timeout although the first send had worked, or the loop replayed a
step. Log every side-effect call, give such calls an idempotency key so
a repeat is recognised and ignored, and require confirmation. Lesson
041 looks at loops that repeat themselves.

</details>

---

## 4. Hands-on: an unhelpful error

1. In `exchange_rate`, change the error to just
   `raise ValueError("unknown currency")`, without the list of codes.
2. Predict, then rerun. What happens to the run in section 2, and to
   the score in section 3?

<details>
<summary>What you should see</summary>

```
    [1] model: CALL {"tool": "exchange_rate", "args": {"currency": "euros"}}
        tool -> {"error": "unknown currency"}
    [2] model: ANSWER I couldn't do that: unknown currency
  correct with tools / from memory                       -> 9 / 10  vs  4 / 10
```

The tool and the model are unchanged; only the error message got worse,
and question 3 went from right to "I couldn't do that". Error messages
are part of the interface the model sees, as much as the contract is.
Say what was wrong **and** what would be accepted. (A real model might
guess "EUR" anyway, but you'd be relying on luck, and on a less common
currency it wouldn't.)

</details>

---

## 5. Hands-on: read the log

After a run, `output/agent_log.jsonl` has one event per line. Write a
short script, in the lesson's folder, that answers: how many calls per
tool, how many failed per tool, how many model replies each question
took, and whether any run hit the step budget. (Hint: `json.loads` each
line, then `collections.Counter`.)

<details>
<summary>What you should see</summary>

```python
import json
from collections import Counter

log = [json.loads(line) for line in open("output/agent_log.jsonl")]
tools = [e for e in log if e["kind"] == "tool"]
per_tool = Counter(e["tool"] for e in tools)
print(per_tool.most_common())
print({t: f"{sum(not e['ok'] for e in tools if e['tool'] == t)}/{n}" for t, n in per_tool.items()})
replies = Counter(e["run"] for e in log if e["kind"] == "model")
print([replies[i] for i in range(10)])
print([e["run"] for e in log if e["kind"] == "stop"])
```

```
[('calculator', 6), ('city_facts', 5), ('exchange_rate', 4), ('days_between', 1), ('save_note', 1)]
{'calculator': '0/6', 'exchange_rate': '1/4', 'days_between': '0/1', 'city_facts': '1/5', 'save_note': '1/1'}
[2, 3, 4, 3, 2, 4, 4, 2, 1, 2]
[]
```

No run hit the budget (the budget experiments in section 4 run after
the file is written). The whole review is a dozen lines, *because* every
event was logged in one consistent shape. That's worth more than any
dashboard: when something goes wrong next month, the questions you'll
need to ask aren't the ones you thought of today.

</details>

---

## 6. Optional puzzle: what should a stopped run return?

When the step budget runs out, `run_agent` returns `None`, not the
model's last reply or a best guess.

a) Why not return the last tool result as the answer?
b) Should the model be told how many steps it has left?
c) Where in the loop would you add a check that the **answer** is
   supported by the tool results?

<details>
<summary>One answer</summary>

a) Because it **isn't an answer**, and the loop can't tell when it
happens to look like one. In the Nakuru question with a budget of 3,
the last result is the calculator's 1800, which is right, by luck. With
a budget of 2 it's Mombasa's elevation, 50, which returned as "the
answer" would be confidently wrong. Returning nothing and logging a
`stop` event tells the caller to retry, ask for help or say "I couldn't
finish", which is honest.

b) Often yes. Telling it ("2 steps left") lets a model wrap up or
explain what it couldn't finish instead of being cut off mid-plan. But
the loop must enforce the budget regardless: a model being told about a
limit isn't the same as the limit.

c) **After the model says ANSWER and before you return it.** For
numbers, check that each one in the answer appears in (or follows from)
a tool result; for refusals, check one of the tools actually failed.
It's a cheap check against the model inventing a figure, and it's the
seed of lesson 043's faithfulness measure.

</details>
