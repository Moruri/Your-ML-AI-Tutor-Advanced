# Lesson 037 - Fine-tuning versus prompting, honestly

**Phase 4 - LLM internals, fine-tuning, agents and advanced RAG** | Week 4, Day 3 | Wednesday 2026-12-09

> **Goal:** Fine-tune a small model on a narrow task and compare it to a
> carefully prompted baseline.

Time: about 75 minutes to read and run, plus the exercises. Needs only
`numpy` and `matplotlib`, downloads nothing, and the script takes a few
seconds on a laptop CPU.

---

For four lessons we've been looking inside models. Today we start
changing them, and the first question deserves a straight answer: do
you need to? "We fine-tuned it" sounds like progress. Often the honest
comparison is a prompt someone spent an afternoon on, and it wins, or
loses by less than the fine-tune costs to keep alive.

The trouble is that most comparisons aren't fair. The fine-tune gets a
week of work and a few thousand labels; the prompt baseline is one
sentence written in five minutes. Or the fine-tune is scored on
messages that look like its training data, and the prompt on everything
else. Today we do it properly: one base model, one held-out test set,
a baseline we actually try to make good, and the bill at the end.

## How to follow along

Venv active, `python` in the repo root:

```bash
python lessons/phase-4-llm-internals-agents-and-rag/lesson-037-fine-tuning-versus-prompting-honestly/lesson.py
```

It saves `output/finetune_vs_prompt.png`: the fine-tuning learning
curve against the prompted baselines, and the cost of each as traffic
grows. Everything is seeded, so your numbers should match these. Words
stand in for tokens, as in lessons 034 and 036.

## 1. The base model and the task

A real version of today would use a small pretrained language model.
To keep everything in numpy and under ten seconds, our "pretrained
model" is a set of **word vectors** learned from general text: count
which words appear near each other, turn the counts into PPMI, and
factorise with an SVD (lesson 016's matrix factorisation, applied to
words). It has never seen a support message, but it has picked up
which words go together:

```
  vocabulary / vector size                               -> 153 words / 24 dimensions
  nearest words to 'refund'                              -> monthly money bill weekend
  nearest words to 'brake'                               -> loose brakes work wheel
  nearest words to 'password'                            -> crashes phone code freezes
  nearest words to 'wallet'                              -> missing found forgot left
  nearest words to 'dock'                                -> seat broken brakes tyre
  nearest words to 'pass'                                -> extra price charge twice
```

The job is narrow and very real: **route rider messages** for our
bike-share service to one of four teams (billing, repair, account,
lost property). Riders write the way riders write, with a bit of
chatter ("thanks", "this morning", "on my phone") around the point:

```
  test messages (held out, never trained on)             -> 2000: 144 dock faults, 155 about passes
    example for billing                                  -> my receipt shows a payment i did not make
    example for repair                                   -> my card the seat was loose after my ride today
    example for account                                  -> i forgot my password and the email never came
    example for lost property                            -> i forgot my bag on a bike at the stadium station
    house rule 1 (team: repair)                          -> my card please refund the money the dock would not release
    house rule 2 (team: account)                         -> the deposit for my monthly pass was not returned
```

The last two lines are what makes this a *narrow* task rather than a
general one. Every organisation has **house rules** that general text
knows nothing about. Here, a dock that won't lock goes to repair even
though the rider is asking for money back (repair fixes the dock and
issues the refund), and anything about a pass goes to account, because
passes live on the rider's account. To the word vectors, "pass" sits
next to "price" and "charge". General knowledge points the wrong way.

One more piece of realism: **4% of all labels are wrong**, in training
and test alike, the way a tired person on a support desk mislabels the
odd ticket. Nobody can score above about 96% on this test set, which
is worth knowing before anyone celebrates a number.

## 2. Prompting carefully

A prompt, in our stand-in, is a short description of each team. The
model averages the word vectors of the message and of each description
and picks the closest team (cosine similarity). Few-shot prompting
adds real example messages to each description. Written rules ("if it
mentions a dock, it's repair") are obeyed whenever the trigger word
appears, the way an instruction-following model follows an explicit
instruction.

```
    prompt                             words/msg  test acc    dock    pass
    plain descriptions                        50     83.9%   43.8%    0.6%
    careful descriptions                      77     84.2%   43.8%    0.6%
    careful + both house rules               107     95.4%   95.8%   97.4%
    rules + 1 example per team               155     95.0%   95.8%   97.4%
    rules + 4 examples per team              299     94.8%   95.8%   97.4%
    rules + 8 examples per team              491     95.2%   95.8%   97.4%
  best prompted accuracy (the baseline to beat)          -> 95.4% (careful + both house rules)
```

Three things to notice.

**Better descriptions barely helped.** Plain and careful descriptions
both route ordinary messages well and both fail the house rules almost
completely: under half the dock faults, and essentially none of the
pass messages, because the descriptions describe the world as general
text sees it.

**Writing the rules down fixed nearly everything.** 84% became 95.4%,
within a hair of the 96% ceiling, for 30 extra words per message. This
is the single most important line in the lesson: before you fine-tune,
find out *why* the prompt is wrong, and if the reason fits in a
sentence, put the sentence in the prompt.

**Examples didn't help once the rules were there**, and they are not
free: eight examples per team multiplies the prompt by almost five.
Examples help most when you can't say what you want; here we could.

So the honest baseline isn't "plain descriptions, 84%". It's **95.4%**
for 107 words of prompt on every single message. That's the number the
fine-tune has to beat.

## 3. Fine-tuning

Fine-tuning here means training the word vectors *and* the output
layer on labelled messages, with softmax cross-entropy and Adam.
We start the output layer from the careful descriptions
**without** the rules, so at zero examples the fine-tune *is* that
84% prompt, and nobody tells it the house rules. Each size is run on
five different random training sets:

```
    labelled per team  train acc  test acc  sd (5 seeds)    dock    pass
                    2     100.0%     85.4%          2.2%   80.3%   16.4%
                    4     100.0%     85.1%          4.3%   85.4%   13.8%
                    8     100.0%     89.5%          2.4%   94.3%   48.6%
                   16      99.1%     92.0%          2.3%   94.4%   60.8%
                   32      98.4%     94.0%          1.3%   89.7%   87.9%
                   64      96.5%     95.9%          0.2%   95.8%   97.4%
                  128      95.9%     96.0%          0.1%   95.4%   97.4%
                  256      95.9%     96.2%          0.0%   95.8%   97.4%
  64 per team, 5x steps at 10x rate: train / test acc    -> 98.5% / 91.7%
  ceiling: test labels that are themselves wrong         -> about 4%, so about 96% is the best anyone can score
  smallest n per team that beats the best prompt         -> 64 (256 labelled messages)
```

The fine-tune **finds the house rules on its own**. The dock rule
shows up after a handful of examples (dock faults are a big, vivid
pattern); the pass rule needs more, because it fights what the word
vectors already believe. By 64 per team both are learned as well as
the written rules, and the fine-tune edges past the prompt at 95.9%,
then flattens against the ceiling. More data than that buys nothing,
because the remaining errors are the wrong labels in the test set.

Read the other columns too, because they are where dishonest
comparisons hide:

- **Train accuracy is useless as evidence.** It's 100% at two
  examples per team, when the model is worse than the prompt. Only the
  held-out column counts.
- **Small-data results are noisy.** At four per team the five runs
  differ by 4.3 points of standard deviation; a single lucky run could
  "prove" almost anything. Report the spread.
- **Training harder hurts.** Same 256 messages, five times the steps at
  ten times the learning rate: training accuracy climbs to 98.5% and
  test accuracy falls to 91.7%. The extra training went into memorising
  the 4% of wrong labels. Gentle fine-tuning, and a held-out set to
  tell you when to stop, matter as much as the data.

The left panel of the figure shows the whole story: the fine-tune
starting at the plain prompt, climbing, and meeting the careful prompt
at about 64 examples per team.

## 4. The honest bill

At equal accuracy, the fine-tuned model has one advantage that grows
with traffic: it doesn't need the prompt. The rules, the descriptions
and the boilerplate are now in the weights.

```
  words per message: best prompt / fine-tuned            -> 118 / 11
  labelling 256 messages at 40 shillings each            -> 10,240 shillings
  saving per message at 0.5 shillings per 1,000 words    -> 0.053 shillings
  messages before the fine-tune pays for its labels      -> 191,402
```

The prices are made up but the shape isn't. Labels are a one-off cost;
prompt words are paid on every call. Below a couple of hundred thousand
messages the prompt is cheaper; above that, the fine-tune wins (right
panel, log scales). For a big service that's a few weeks of traffic.
For an internal tool it may be never. And we haven't counted the
engineer's time, or the cost of running your own model instead of
calling one.

Now the part that usually gets left out. Next month the service adds a
fifth team, **safety**, for accidents and injuries:

```
  new safety team: prompt with one new line, safety acc  -> 100.0%
  new safety team: prompt, all five teams                -> 95.9%
  fine-tuned (64/team): where safety messages go         -> billing 68, repair 138, account 186, lost property 2
```

The prompt takes one new line, ten words long, and routes every safety
report correctly on the same day. The fine-tuned model **cannot say
"safety"**: it was trained on four teams, so every one of 394 accident
reports goes somewhere wrong, mostly to account and repair, where
nobody is watching for injured riders. The fix is new labels and a new
training run, and until then the old model is quietly dangerous.

That's the real trade. A prompt is **cheap to change and expensive to
run**. A fine-tune is **cheap to run and expensive to change**. Stable,
high-volume tasks with rules you can't fully write down lean towards
fine-tuning; tasks that change, or that you're still discovering, lean
towards prompting. Plenty of teams do both: a prompt while the task
settles, a fine-tune once it has stopped moving and the traffic
justifies it.

## What to remember

- Compare against a baseline you **actually tried to make good**: same
  base model, same held-out test set, and the prompt's failures read
  and fixed before anyone fine-tunes.
- If the reason the prompt fails **fits in a sentence**, put the
  sentence in the prompt. Examples help when you can't say what you
  want; rules help when you can.
- Fine-tuning **learns rules nobody wrote down**, but needs enough
  labels: here 64 per team to match a careful prompt. Rules that fight
  what the base model already believes need the most data.
- Train accuracy proves nothing, small-data results need **several
  seeds**, and **label noise** sets a ceiling nobody can beat. Training
  harder past that point memorises the noise.
- A prompt is cheap to change and costs on **every call**; a fine-tune
  is cheap to run and costs on **every change**. A new label is a
  one-line prompt edit and a full retraining for a fine-tune.

## What to do now

1. Run `lesson.py` and look at `output/finetune_vs_prompt.png`.
2. Do the exercises in [`exercises.md`](exercises.md).
3. Next: lesson 038, **LoRA and parameter-efficient fine-tuning, by
   intuition**. Today we trained every weight of a tiny model. With
   billions of weights that stops being an option, so next we freeze
   the model and train a small correction on top.
