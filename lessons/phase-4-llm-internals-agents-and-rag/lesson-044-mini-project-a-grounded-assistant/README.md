# Lesson 044 - Mini-project: a grounded assistant

**Phase 4 - LLM internals, fine-tuning, agents and advanced RAG** | Week 4, Day 6 | Monday 2026-12-14

> **Goal:** Ship a tiny retrieve-then-generate (or tool-using) assistant
> with an evaluation report, not just a demo.

Time: about 90 minutes to read and run, plus your own track and
write-up. Needs only the standard library, `numpy` and `matplotlib`,
downloads nothing, and the script runs in a couple of seconds on a
laptop CPU.

---

Phase 4 opened up the language model and then put it to work.
Tokenisers, sampling, the KV cache and context windows (033-036);
fine-tuning, LoRA and preference data (037-039); agents that call
tools, and the ways their loops break (040-041); retrieval done
carefully, and evaluated honestly (042-043). Today you put the last
four lessons together and do the whole job, the way lessons 010, 020
and 032 did: a real question from a named person, a plan written before
any results, baselines you must beat, an evaluation that can't cheat,
and a short note that ends with what to do.

The two tracks:

- **A. A help-screen assistant** (worked in full below): answers rider
  questions from the Mji Bikes handbook, calls a tool for arithmetic,
  and hands over to a person when the handbook doesn't say.
- **B. Your own documents** (starter): the same pipeline over a
  different set of documents, with your own questions and your own
  report. The starter points it at this course's phase 4 lessons.

Read track A even if you choose B. The method is the same; only the
documents change.

## The question

Wanjiru runs rider support at Mji Bikes, the made-up bike-share from
lesson 042. Her team answers every question that comes in through the
app's Help screen, and a lot of them are in the handbook. Her question:

> *Can we put an assistant on the Help screen that answers from the
> handbook, so fewer questions reach my team, without telling riders
> wrong things?*

The last clause is the whole project. A wrong answer about a damage
deadline or a refund isn't a small error: the rider acts on it, comes
back to support anyway, angrier, and sometimes Mji Bikes owes them
money. An assistant that answers everything is easy to build. One that
knows when to stop is the job.

## How to follow along

Venv active, `python` in the repo root:

```bash
python lessons/phase-4-llm-internals-agents-and-rag/lesson-044-mini-project-a-grounded-assistant/lesson.py
```

It reads the handbook from lesson 042's folder and saves
`output/assistant.png`. Everything is deterministic, so your numbers
should match these.

The parts are lessons 042 and 043's, gathered into an `Index` class so
the whole thing can be rebuilt from a new version of the handbook in
one line (section 4 needs that). The same stand-ins apply: a hand-built
embedding and an extractive generator instead of downloaded models.
Everything about the *method* carries over unchanged when you swap real
models in.

## 0. Write the plan before you look

Written before any of the numbers below were run:

1. **Outcomes and their cost.** Every question ends one of three ways.
   **Right**: the rider is helped, the team never sees it; cost 0.
   **Handover**: "The handbook doesn't say. I'll pass you to a
   person."; the team answers it, as today; cost 1. **Wrong**: the
   rider is misled and comes back anyway; cost **4** (Wanjiru's
   estimate: the ticket, plus the goodwill, plus the occasional
   refund). The metric is **cost per 100 questions**. Today, with
   every question going to a person, that's 100.
2. **Data.** **Dev**: lesson 043's 45 questions (its test set has been
   used, so it joins dev). **Test**: 30 questions from Wanjiru's
   support inbox, written down by her team before the assistant
   existed, sealed until section 5. They're labelled the same way as
   lesson 043's: gold section(s), required facts, a slice.
3. **Baselines.** "Everyone to a person" (today); naive RAG from lesson
   042 (fixed chunks, embedding search, best sentence); and the
   grounded pipeline from lesson 043 (hybrid search, reranking, two
   sentences, abstention at tau = 0.45). The assistant must beat the
   strongest of these.
4. **Tuning.** The abstention threshold, and every choice of part, on
   dev only. Paired bootstrap intervals on every comparison.
5. **Stress tests.** The handbook changes; riders type badly.
6. **Decision rule.** Recommend a **pilot** if, on the sealed test, the
   assistant costs less than "everyone to a person" with the paired
   interval below zero, **and** the exact upper 95% bound on its
   wrong-answer rate is below 15%. Anything else: don't ship.

The cost of 4 is the most important number in the plan, and it's a
business judgement, not a statistical one. It decides how cautious the
assistant should be, and exercise 3 shows how much the answer moves
when it changes. Write it down first, so nobody picks the cost that
makes the results look best.

## 1. The assistant

Lesson 043 ended with a list of failures, and each new part is aimed
at one of them:

- **Spelling.** A question word the handbook has never seen is mapped
  to the closest word it has: one edit for words of five letters or
  more, two edits for seven or more, and never to a word that just adds
  or drops an ending ("include" stays "include"). "E71" becomes "E-71",
  but a code that doesn't exist, like E-99, is left alone.
- **A fare tool.** "How much does a 20-minute ride cost?" needs
  arithmetic, which a sentence-picker can't do. When a question asks
  for the cost of a ride of N minutes, the tool reads the unlock fee and
  the minute rate **from the retrieved handbook text**, not from code,
  and computes. Lesson 040's rule: the tool has a narrow contract, and
  its numbers have a source.
- **Abstention, tuned by cost.** Lesson 043's two rules: hand over if
  the question names a code the context doesn't contain, or if the
  context covers too little of the question. The threshold is now
  chosen to minimise **cost**, not to maximise right answers.

Here it is on four dev questions, with its trace (lesson 040's habit:
every step logged):

```
    Q: refnd for a duble charge?
       spelling: 'refnd for a duble charge?' -> 'refund for a double charge?'
       retrieved: Billing problems | Plans > Annual plan | Riding an e-bike
       answer: coverage 1.00
       A: Cancellations in the first 30 days get a pro-rated refund; after that the plan cannot be refunded.
    Q: How much does a 20-minute pay-as-you-go ride cost in total?
       retrieved: Plans > Monthly plan | Plans > Pay as you go | Billing problems
       tool: fare(50 + 5 x 20 = 150)
       A: A ride of 20 minutes on pay as you go costs KES 150: KES 50 to unlock plus 20 minutes at KES 5 per minute.
    Q: What does E-42 on the dock mean?
       retrieved: Dock screen codes > E-17 | Dock screen codes > E-23 | Dock screen codes > E-71
       abstain: a code in the question is not in the context
       A: The handbook doesn't say. I'll pass you to a person.
    Q: Can I take my dog on a bike?
       retrieved: Billing problems | Lost property | Dock screen codes > E-71
       abstain: coverage 0.57 < 0.7
       A: The handbook doesn't say. I'll pass you to a person.
```

The first one is worth a minute. Spelling did its job: "refund for a
double charge" now retrieves the billing section first, which lesson
043's pipeline couldn't do. The answer is still **wrong**: the
generator preferred the annual plan's refund sentence, because "refund"
appears in it word for word, while the billing section says "reverse
the fare". Fixing one stage exposed the next one. The trace makes that
a two-minute diagnosis instead of an afternoon.

The other three work as designed: the tool does the sum from the
handbook's own numbers, E-42 is caught by the identifier rule, and the
dog question is handed over on coverage, which lesson 043's threshold
of 0.45 let through.

## 2. Baselines and the assistant, chosen on dev

First the threshold, chosen by cost:

```
      tau  right handover  wrong cost/100 q
     0.30     30        4     11      106.7
     0.40     30        6      9       93.3
     0.45     30        7      8       86.7
     0.50     30        7      8       86.7
     0.55     27       12      6       80.0
     0.60     26       14      5       75.6
     0.65     26       15      4       68.9
     0.70     26       16      3       62.2
     0.75     25       17      3       64.4
     0.80     23       19      3       68.9
     0.90     22       21      2       64.4
  chosen by dev cost                                     -> tau = 0.7
```

Moving from 0.45 to 0.7 gives up 4 right answers and removes 5 wrong
ones. At 4 units per wrong answer and 1 per handover, that's a clear
win: 62 instead of 87. Above 0.7 the assistant starts handing over
questions it was getting right, and cost creeps back up. (Lesson 043
picked tau to get every dev question right; here we pick it to cost
the least. Different goal, different threshold.)

Then every system on dev, plus the assistant with each new part removed
in turn (an **ablation**: does each part earn its place?):

```
    system                               right handover   wrong unfaith. cost/100 q
    everyone to a person                  0/45    45/45    0/45      0        100
    naive RAG (042)                      15/45     0/45   30/45      2        267
    grounded (043)                       29/45     9/45    7/45      0         82
    assistant                            26/45    16/45    3/45      0         62
    assistant without spelling           26/45    17/45    2/45      0         56
    assistant without the fare tool      25/45    17/45    3/45      0         64
    assistant without abstaining         31/45     0/45   14/45      0        124
```

![right, handed over and wrong for each system, on dev and on the sealed test](output/assistant.png)

- **Naive RAG costs 267**, more than two and a half times doing
  nothing. Answering everything, a third of it right, is worse than
  not having an assistant. That's the most important line in the table
  for anyone who thinks a demo is a product.
- **The assistant answers fewer questions right than lesson 043's
  pipeline** (26 against 29) and costs less (62 against 82), because it
  gets 3 wrong instead of 7. On purpose.
- **Without abstaining**, it gets the most right of anything (31) and
  costs 124. Abstention is the part that matters most, by far.
- **The fare tool** earns one question on dev (cost 64 without it).
- **Spelling looks like it hurts**: 56 without it, 62 with. On these 45
  questions it changes exactly one outcome, "refnd for a duble charge?",
  from a handover into the wrong answer we saw in section 1. Taken
  alone, this table says drop it. Section 4 says otherwise, and it's
  worth seeing why before deciding.

`unfaith.` counts answers lesson 043's faithfulness checker rejects.
The tool's answers contain numbers that aren't in the handbook (150,
20); the checker accepts them because it's given the tool's sources,
the question and the tool's own working, as extra context. That's
lesson 041's provenance rule again: a number needs a source, and a tool
call is a source.

## 3. Is the gain real?

Paired by question, on dev, in cost per 100 questions:

```
  assistant minus everyone to a person                   -> -38  [-64, -4]  (differ on 29 of 45)
  assistant minus naive RAG (042)                        -> -204  [-256, -151]  (differ on 29 of 45)
  assistant minus grounded (043)                         -> -20  [-56, +11]  (differ on 11 of 45)
```

Better than doing nothing, with an interval clear of zero, but not by
much at the near end (-4). Far better than naive RAG. Against lesson
043's pipeline, 20 points cheaper, and the interval crosses zero: on 45
questions, with only 11 that the two systems handle differently, we
can't call it. The test will have to.

What's still wrong on dev:

```
    [two-section] Which plan includes longer rides, monthly or annual?
        -> It includes unlimited rides of up to 45 minutes each; after that, the pay-as-you-go minute rate applies. If a 
    [messy] refnd for a duble charge?
        -> Cancellations in the first 30 days get a pro-rated refund; after that the plan cannot be refunded.
    [unanswerable] What time do staffed docks open?
        -> Helmets are strongly recommended for everyone and are free to borrow at staffed docks.
```

A comparison across two sections (a job for a second tool, or a real
model), the generator fault from section 1, and the near-miss
unanswerable from lesson 043 that mentions staffed docks. Three wrong
answers out of 45, each one understood.

## 4. Stress tests

**(a) The handbook changes.** Prices go up (annual KES 14,000 to
16,000; the minute rate 5 to 6) and the monthly damage deadline moves
from 24 to 48 hours. Nothing is retrained. We rebuild the index from
the new text, one line, and ask again:

```
    Q: How much does the annual plan cost?
       old handbook: The annual plan costs KES 14,000 for twelve months, paid upfront. Rides of up to 60 minute
       new handbook: The annual plan costs KES 16,000 for twelve months, paid upfront. Rides of up to 60 minute  [right]
    Q: How long do I have to report damage on the monthly plan?
       old handbook: If a bike is damaged while you are riding it, report the damage in the app within 24 hours
       new handbook: If a bike is damaged while you are riding it, report the damage in the app within 48 hours  [right]
    Q: How much does each minute cost on pay as you go?
       old handbook: Each ride costs KES 50 to unlock plus KES 5 per minute, paid from your M-Pesa wallet when 
       new handbook: Each ride costs KES 50 to unlock plus KES 6 per minute, paid from your M-Pesa wallet when   [right]
    Q: How much does a 20-minute pay-as-you-go ride cost in total?
       old handbook: A ride of 20 minutes on pay as you go costs KES 150: KES 50 to unlock plus 20 minutes at K
       new handbook: A ride of 20 minutes on pay as you go costs KES 170: KES 50 to unlock plus 20 minutes at K  [right]
  all dev questions, new handbook (answers updated)      -> right 26, handover 16, wrong 3, cost 62
```

All four changed answers update, including the tool's, because it reads
its rates from the document. Across all 45 dev questions (with the four
gold answers updated), the totals come out exactly as before: 26 right,
3 wrong, cost 62. This is RAG's best argument, and lesson
037's comparison in practice: a fine-tuned model would still believe
last year's prices (lesson 043's memory-prone generator, for real)
until someone retrained it.

**(b) Riders type badly.** The dev questions again, lower-cased,
punctuation stripped, and a letter dropped from about a third of the
longer words, the way people type on a phone:

```
  for example                                            -> how much does the annual plan cost
  for example                                            -> how long do i have to report damae on an annul plan
  for example                                            -> how long do i have to report damage on the monthly plan
    system                               right handover   wrong unfaith. cost/100 q
    grounded (043), messy                22/45    16/45    7/45      0         98
    assistant, messy                     23/45    20/45    2/45      0         62
    assistant without spelling, messy    18/45    25/45    2/45      0         73
```

Here **spelling earns its place**: on messy input it turns five
handovers into right answers and costs 62 against 73 without it. Lesson
043's pipeline, which had no spelling and a lower threshold, falls to
98, barely better than no assistant at all.

So, keep spelling or drop it? On clean dev it cost one wrong answer; on
messy dev it saved 11 points. Wanjiru's inbox is typed on phones. We
keep it, and we write down that it's a judgement call made on dev
evidence, before opening the test. (Both stress tests are built from
dev questions, so this decision doesn't touch the test.)

## 5. Open the sealed test, once

```
    system                               right handover   wrong unfaith. cost/100 q
    everyone to a person                  0/30    30/30    0/30      0        100
    naive RAG (042)                       5/30     0/30   25/30      1        333
    grounded (043)                       15/30     8/30    7/30      0        120
    assistant                            14/30    16/30    0/30      0         53
  test: assistant minus everyone to a person             -> -47  [-63, -30]  (differ on 14 of 30)
  test: assistant minus grounded (043)                   -> -67  [-127, -17]  (differ on 14 of 30)
  test: answerable answered right                        -> 14/21
  test: unanswerable handed over                         -> 9/9
  test: wrong answers | exact upper 95% bound on the rate -> 0/30 | 11.6%

    Every test question the assistant got wrong:
    (none)
```

The support inbox is harder than dev in one specific way: **9 of 30
questions have no answer in the handbook** (accounts, passengers,
reservations, Airtel Money). That's what a real inbox looks like, and
it's exactly where the baselines fall apart. Naive RAG answers all 30
and costs 333. Lesson 043's pipeline costs **120**, more than having no
assistant, because it answers 7 questions wrongly. The assistant hands
over all 9 unanswerables, gets 14 of the 21 answerable ones right, and
gets **none** wrong. Cost 53.

Both paired intervals are clear of zero. Zero wrong in 30 doesn't mean
the wrong rate is zero: the exact upper 95% bound is 11.6% (the rule of
three from lesson 043 gives 3/30 = 10%, close). That's under the 15% in
the plan, so by the rule written in section 0 the answer is: **pilot**.

Where it handed over a question it could have answered:

```
    [paraphrase] Whats the price per minute if I dont have a plan?              abstain: coverage 0.55 < 0.7
    [paraphrase] I got charged for a ride I never took!!                        abstain: coverage 0.68 < 0.7
    [paraphrase] Can my 16 year old son ride alone?                             abstain: coverage 0.63 < 0.7
    [sibling] Does the annual plan include rides up to an hour?              abstain: coverage 0.54 < 0.7
    [messy] is the e bike ok in heavy rain puddles                         abstain: coverage 0.44 < 0.7
    [direct] How do I cancel my monthly subscription?                       abstain: coverage 0.67 < 0.7
    [messy] left my phone in the basket                                    abstain: coverage 0.67 < 0.7
```

All seven are paraphrases or messy questions that fell just under the
threshold: "subscription" for "plan", "an hour" for "60 minutes",
"phone" (the thing left behind) where the handbook says "items". This
is the price of caution, and it's paid in handovers, not wrong
answers. It's also the clearest list of what to improve next: a real
embedding model (or a small synonym list maintained by the support
team) would recover most of them.

The test is now used. Any change made after reading that list gets
judged on new questions from the inbox, not these.

## 6. The write-up

> **Help-screen assistant: run a four-week pilot.**
>
> **What we tested.** An assistant that answers rider questions from
> the handbook, works out pay-as-you-go fares, and hands over to the
> team when the handbook doesn't say. Scored on 30 questions from the
> support inbox that nobody had used while building it, against three
> alternatives, including today's "everything goes to a person".
>
> **What we found.** It answered 14 of the 30 correctly, handed the
> other 16 to the team, and **gave no wrong answers**. With a wrong
> answer counted as four times as costly as a handover, that's **53
> units of support work per 100 questions instead of 100**, roughly
> half the load. It handed over all 9 questions the handbook can't
> answer. A simpler version that answers everything would have *added*
> work (333 per 100), and so would our earlier, less cautious
> prototype (120).
> When the handbook changes, the answers change the same day; nothing
> needs retraining.
>
> **What to do.** Put it on the Help screen for four weeks, with a
> "this didn't help" button on every answer. The team reviews every
> answer marked unhelpful and a random 20 a week.
>
> **What's next.** Seven of the 16 handovers were questions the
> handbook does answer, phrased differently ("subscription", "an
> hour"). A better language model for search, or a short synonym list
> kept by the team, should recover most of them.
>
> **What would change our mind.** More than 1 wrong answer in 20
> reviewed in any week; or fewer than a third of questions answered.
> Either one: switch it off and look.

Same rules as lessons 010, 020 and 032: lead with the action, give the
numbers in units the reader cares about ("support work per 100
questions", not "recall@3"), say where it breaks, leave a tripwire.
And note what the write-up does **not** say. It doesn't say "the
assistant is 100% accurate", which is what 0 wrong of 30 tempts you to
write. It says the wrong rate is low enough to pilot, and how we'll
know if it isn't.

## 7. Track B: your own documents (starter)

The pipeline doesn't know anything about bikes except two things: the
embedding stand-in's word groups, and the fare tool. Everything else
(chunking by headings, BM25, fusion, reranking, coverage, the
evaluation) works on any Markdown. The starter runs BM25 over the
READMEs of this course's earlier phase 4 lessons, one chunk per
section:

```
  lesson READMEs | section chunks                        -> 11 | 81
    What is reciprocal rank fusion?
      lesson-042 > 3. Hybrid retrieval: reciprocal rank fusion
      lesson-042 > What to remember
      lesson-043 > How to follow along
    Why does the KV cache use so much memory?
      lesson-035 > 3. How big the cache gets
      lesson-035 > 4. Shrinking the cache
      lesson-035 > What to do now
```

Both questions land on the right lesson's section first, with nothing
but word counts. Documents written by one careful author, full of
exact technical terms, are BM25's home ground; that's worth knowing
before you reach for anything fancier.

Your job:

1. **Pick documents you know well**: these lessons, a manual for
   something you own, your team's wiki pages, a course syllabus. Know
   them well enough to say whether an answer is right.
2. **Write the plan first**: who would use the assistant, what a wrong
   answer costs them compared with "I don't know", and your decision
   rule.
3. **Write 40 questions** before running anything: a dev set of 25 and
   a sealed test of 15, with gold sections, facts and slices, and at
   least a quarter unanswerable.
4. **Build the baselines**: BM25 alone, then hybrid with an embedding
   (drop the bike-share word groups; without them the stand-in is a
   bag of random word vectors, so if you can, use a real embedding
   model here, the method doesn't change). Tune tau by cost on dev.
5. **Stress it** in the way your documents are likely to break: a new
   version of a page, a near-duplicate page, typos.
6. **Open the test once** and write one screen for your user.

A fair result might be "BM25 alone answers 9 of 15 with 1 wrong, and
the hybrid doesn't help on documents this full of exact terms". That's
fine, as long as it's measured.

## How your write-up will be judged

Whichever track you pick:

1. **A real question** from a named user, written down first.
2. **A plan before results**: outcomes and their costs, splits,
   baselines, decision rule.
3. **An eval set built on purpose**: slices, unanswerable questions,
   labels by section, a test opened once.
4. **Retrieval and generation measured separately**, so every failure
   has an owner.
5. **An ablation**: does each part you added earn its place?
6. **A stress test** that matches how your documents will change and
   how your users will type.
7. **One screen of write-up** that leads with the action, including
   "don't ship" if that's the answer.

## What phase 4 gave you

- **033-036:** what a language model actually sees and does: tokens,
  sampling, the KV cache, and the limits of the context window.
- **037-039:** changing a model's behaviour: when to fine-tune and
  when to prompt, LoRA, and preference data at a small scale.
- **040-041:** agents that call tools with contracts, logs and
  budgets, and the guards that catch them when they break.
- **042-043:** retrieval built carefully (chunks, hybrid search,
  reranking) and evaluated honestly (slices, faithfulness, who to
  blame).
- **044:** all of it in one small assistant, judged by what it costs
  the people who'd use it, including the questions it should refuse.

## What to do now

1. Run `lesson.py` and compare `output/assistant.png` with sections 2
   and 5.
2. Do the exercises in [`exercises.md`](exercises.md). The last one is
   your own track, end to end.
3. Phase 5 starts tomorrow with lesson 045, **Data that doesn't fit in
   memory**, and lesson 046, **Streaming, windows and late events**:
   processing data too big for RAM, and data that never stops arriving.
