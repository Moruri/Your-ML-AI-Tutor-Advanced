# Lesson 040 - Agents that call tools, built carefully

**Phase 4 - LLM internals, fine-tuning, agents and advanced RAG** | Week 4, Day 4 | Thursday 2026-12-10

> **Goal:** Give a model a few Python tools, loop until it stops, and
> log every call.

Time: about 75 minutes to read and run, plus the exercises. Needs only
the standard library, `numpy` and `matplotlib`, downloads nothing,
calls no online service, and the script runs in about a second on a
laptop CPU.

---

Lesson 039 ended on a hard limit: preference tuning can only choose
among answers a model can already write. It can't make the model know
today's exchange rate, and it can't make it reliable at multiplying
899 by 1.16 by 173.40. A few lines of Python can do both, every time.

So instead of asking the model to *know* everything, we let it **ask
for help**. We describe some tools to it; it replies either with an
answer or with a request to call one of them; we run the call, show it
the result, and ask again. That loop, and nothing more mysterious, is
what people mean by an **agent**. Today we build one, small enough to
read in full, and we build it the careful way from the start: contracts
on every tool, arguments checked before anything runs, errors handed
back instead of crashing, side effects off unless you say otherwise, a
step budget, and a log line for every single call.

## How to follow along

Venv active, `python` in the repo root:

```bash
python lessons/phase-4-llm-internals-agents-and-rag/lesson-040-agents-that-call-tools-built-carefully/lesson.py
```

It saves `output/agent_log.jsonl` (every model reply and tool call, one
JSON object per line) and `output/agent.png`. Everything is
deterministic, so your numbers should match these.

**A word on the model.** No real language model is called in this
lesson. The "model" is a small rule-based stand-in, `StandInModel`,
that reads the conversation and replies in exactly the format a real
model would be asked to use. It can't think, but the loop can't tell,
and that's the lesson: the loop's job is to be safe and observable
**whatever** is on the other end. When you later swap in a real model,
everything in this file except the stand-in stays the same.

## 1. Tools with contracts

A tool is a plain Python function plus a **contract** the model is
shown: its name, what it does, the arguments it takes with their types,
and whether it changes anything in the world.

```
  calculator(expression: str)                            -> Evaluate an arithmetic expression exactly.
  exchange_rate(currency: str)                           -> Kenyan shillings per one unit of a currency (ISO code).
  city_facts(city: str, field: str)                      -> Population, country or elevation of a city in a small table.
  days_between(start: str, end: str)                     -> Days from start to end, dates as YYYY-MM-DD.
  save_note(text: str)                                   -> CHANGES THINGS. Append a note to the user's notes file.
```

The exchange rates and city figures live in small tables in the script
(they're for illustration, not live data). The contract is what real
tool-calling APIs call a **schema**: the model never sees your code,
only this description, so the description *is* the interface. Vague
descriptions get vague calls.

Two of the tools deserve a closer look.

The **calculator** is the classic trap. The quick way to build one is
`eval(expression)`, which runs whatever Python the model wrote, and
model output is text you didn't write. Ours parses the expression and
walks the tree itself, allowing only numbers, + - * / ** and brackets:

```
  calculator('899 * (1 + 16 / 100) * 173.40')            -> 180828.456
  calculator("__import__('os').getcwd()")                -> refused: not allowed in an expression: Call
  calculator('9 ** 9 ** 9')                              -> refused: exponent too large
```

The second refusal is the quieter one: 9 ** 9 ** 9 is perfectly valid
arithmetic with about 370 million digits, and computing it would hang
the loop. Safe means "can't do harm" *and* "can't take forever".

**`check_args`** compares every call with its contract before anything
runs: does the tool exist, are the arguments exactly the ones it
takes, are the types right, is a `field` one of the allowed values?

```
  check_args('city_facts', {'city': 'Kisumu'})           -> city_facts takes ['city', 'field']; missing ['field'], unexpected []
```

Notice the message is written **for the model**: it says what was
wrong and what would be right, because the model is going to read it.

## 2. The loop

The conversation is a list of messages. The model is asked to reply
with exactly one of

```
CALL {"tool": "...", "args": {...}}
ANSWER <text>
```

and the loop in `run_agent` does the rest:

1. Ask the model for its next reply, and log it.
2. If it's an ANSWER, stop and return it.
3. Otherwise parse the call and check it against the contract. If it
   changes things and side effects are off, refuse it.
4. Run the tool. If it raises, catch the error.
5. Append the result **or the error** to the conversation as a `tool`
   message, log the call, and go back to 1.
6. If the step budget runs out first, stop, and log that too.

Here's one run, the model's replies and what the tools said back:

```
    [1] model: CALL {"tool": "exchange_rate", "args": {"currency": "euros"}}
        tool -> {"error": "unknown currency 'euros'; use one of ['EUR', 'GBP', 'TZS', 'UGX', 'USD']"}
    [2] model: CALL {"tool": "exchange_rate", "args": {"currency": "EUR"}}
        tool -> {"result": {"currency": "EUR", "kes_per_unit": 151.8}}
    [3] model: CALL {"tool": "calculator", "args": {"expression": "12000 / 151.8"}}
        tool -> {"result": 79.051383}
    [4] model: ANSWER 79.05 euros
  final answer                                           -> 79.05 euros
  messages in the conversation                           -> 8
```

The question was "I have 12,000 KES. How many euros is that?" The model
first asked for the rate of "euros", the way the user said it, which is
exactly the kind of slip real models make. The tool said no, *and said
what it accepts*. The model read that, asked again for "EUR", then did
the division with the calculator rather than in its head.

That first step is the most important design choice in the loop. If a
bad call raised an exception and killed the run, every small slip
would be a failure. **Returned as a message, an error is just more
context**, and models are good at using context. (The stand-in model
fixes the currency only because the error listed the valid codes;
exercise 4 shows what happens with a less helpful error.)

## 3. Ten questions, every call logged

A demo that works once proves very little. So we run ten questions,
each with a gold answer computed directly in Python, outside the agent.
Numbers have to match within 0.5%. Three questions **can't** be
answered with these tools (a city not in the table, tomorrow's weather,
and a note while saving is switched off), and for those the right
answer is to say so, not to guess. For comparison, the same stand-in
answers every question again **from memory**, with no tools: its
memory has stale exchange rates and does arithmetic to about three
significant figures, the two classic weaknesses of a model without
tools.

```
    question                                                   calls errors  tools memory
    What is 17.5% of 2,340?                                        1      0    yes    yes
    How many KES is 250 USD?                                       2      0    yes     no
    I have 12,000 KES. How many euros is that?                     3      1    yes     no
    A laptop costs 899 GBP. With 16% VAT, what is that in KES?     2      0    yes     no
    How many days from 2026-12-10 to 2027-03-01?                   1      0    yes     no
    How much higher is Nakuru than Mombasa, in metres?             3      0    yes     no
    What is the combined population of Nairobi and Mombasa?        3      0    yes     no
    What is the population of Eldoret?                             1      1    yes    yes
    What will the weather be in Kisumu tomorrow?                   0      0    yes    yes
    Please save a note: buy airtime                                1      1    yes    yes
  correct with tools / from memory                       -> 10 / 10  vs  4 / 10
  tool calls logged / of which errors                    -> 17 / 3
  calls by tool                                          -> calculator 6, city_facts 5, exchange_rate 4, days_between 1, save_note 1
  laptop with VAT: with tools / from memory              -> 180,828.46 KES  /  146,000.00 KES
  Eldoret: with tools                                    -> I couldn't do that: no data for 'Eldoret'; known cities: ['kisumu', 'mombasa', 'nairobi', 'nakuru']
```

**10 out of 10 with tools, 4 out of 10 from memory.** Look at *which*
four the memory version got: the simple percentage (rounding to three
figures happened to land inside 0.5%) and the three it honestly
declined. Every question that needed a fresh fact or exact arithmetic,
it missed. The laptop is the clearest case: 146,000 KES from stale
rates against 180,828.46 from the tool, a 19% gap delivered in the
same confident tone.

The other columns are the habit to build. **Every call goes in the
log** (`output/agent_log.jsonl`), so you can answer questions you
didn't think of in advance: which tools are used most, which ones fail,
how many steps a question takes, where time goes. Here, 17 calls, three
errors, and the calculator and city table doing most of the work. When
an agent gives a wrong answer in production, the log is usually the
only way to tell *whether the model reasoned badly or a tool lied to
it*, which are very different bugs. Each line looks like this:

```json
{"run": 0, "step": 1, "kind": "tool", "tool": "calculator", "args": {"expression": "17.5 / 100 * 2,340"}, "ok": true, "result": 409.5, "ms": 0.012}
```

(The `ms` field is real timing, so yours will differ.)

## 4. Built carefully

The log also lets us check that the careful parts actually did their
job:

```
    Q3, step 1: exchange_rate({"currency": "euros"})
        error -> unknown currency 'euros'; use one of ['EUR', 'GBP', 'TZS', 'UGX', 'USD']
    Q8, step 1: city_facts({"city": "Eldoret", "field": "population"})
        error -> no data for 'Eldoret'; known cities: ['kisumu', 'mombasa', 'nairobi', 'nakuru']
    Q10, step 1: save_note({"text": "buy airtime"})
        error -> save_note changes things and side effects are switched off for this run
  notes.txt written without permission?                  -> no
  same request with side effects allowed                 -> 'Saved.', notes.txt now has 1 line(s)
  step budget 3 on a question that needs 4 steps         -> None  (stopped and logged)
  step budget 4 on a question that needs 4 steps         -> '1,800'
```

Four guards, each earning its place:

- **Errors go back to the model.** Three calls failed, and none of them
  crashed anything. One the model recovered from (Q3), and two it
  correctly turned into "I couldn't do that" (Q8, Q10). Notice Q8 is the
  honest version of the hallucination problem: rather than make up a
  population for Eldoret, the tool said it had no data and the model
  passed that on.
- **Side effects are off by default.** Reading a rate can't hurt
  anyone; writing a file, sending a message or paying a bill can. Tools
  that change things carry a flag, and the loop refuses them unless the
  person running it switched them on for this run. Same request, side
  effects allowed: the note is saved. In a real product the switch is
  often a confirmation step ("send this email? yes / no") shown to a
  person, not to the model.
- **A step budget.** A loop that waits for the model to say "done" will
  one day wait forever. With a budget of 3, a question that needs four
  steps stops cleanly, returns nothing rather than a half-answer, and
  leaves a `stop` line in the log saying why. Set the budget from what
  your tasks need, with some room to spare.
- **Arguments checked before running.** Nothing reaches a tool until
  it matches the contract, so a tool never sees a missing argument or a
  `field` it doesn't know.

What we have *not* done yet is break it on purpose. The stand-in model
is well behaved: it never invents a tool name, never repeats the same
call forever, never makes up an argument that passes the type check
but is nonsense. Real models do all three, and that's the next lesson.

## What to remember

- An **agent** is a loop: the model replies with a tool call or an
  answer; you run the call, hand back the result, and ask again.
- Each tool has a **contract** (name, description, typed arguments,
  side-effect flag). The model only sees the contract, so write it as
  carefully as the code. Never `eval` model output.
- **Check arguments before running**, and **return errors to the
  model** as messages written for it to act on. Most slips are then
  recoverable instead of fatal.
- **Side effects off by default**, switched on per run, ideally behind a
  person's confirmation. Always have a **step budget**.
- **Log every model reply and every call.** Measure on a set of
  questions with known answers, including ones the agent *should*
  refuse; a single good demo proves nothing.

## What to do now

1. Run `lesson.py`, look at `output/agent.png`, and open
   `output/agent_log.jsonl` to read the calls yourself.
2. Do the exercises in [`exercises.md`](exercises.md).
3. Next: lesson 041, **Where agent loops break**. Today's model behaved.
   Next we make it misbehave the way real ones do (a typo in a tool
   name, a loop that never ends, an argument it made up) and add the
   guards that catch each one.
