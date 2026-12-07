# Lesson 033 - Exercises

Three quick checks, two hands-on experiments, and an optional puzzle.
Predict first, then run.

Activate your venv. For the hands-on tasks, copy `lesson.py` somewhere
of your own and edit the copy. From the repo root:

```bash
mkdir -p my_work_033
cp lessons/phase-4-llm-internals-agents-and-rag/lesson-033-tokenisers-bytes-subwords-and-what-gets-lost/lesson.py my_work_033/
cd my_work_033
python lesson.py
```

A full run takes about ten seconds. The useful pieces: `BPE(text,
n_merges)` trains a tokeniser, `.encode(text)` and `.decode(ids)` do
what they say, `.pieces(ids)` shows the tokens as text, `TRAIN_TEXT`,
`EN_HELD`, `SW_HELD` and `SPANISH` are the texts, and `PAT` is the
pre-tokeniser.

---

## 1. Four merges by hand

A tiny corpus, already split into words (ignore spaces for this one):

| Word | Count |
|------|-------|
| low | 5 |
| lower | 2 |
| newest | 6 |
| widest | 3 |

Run BPE for four merges. When two pairs tie, take the one that comes
first alphabetically.

a) List the four merges in order.
b) How does the trained tokeniser split `lowest`? And `newer`?
c) Why does `newer` come out so badly, when `new` appears six times in
   the corpus?

<details>
<summary>Check yourself</summary>

a) Pair counts at the start: `es` 9, `st` 9, `we` 8, `lo` 7, `ow` 7,
`ne` 6, `ew` 6, and so on. `es` and `st` tie at 9, so **`es`** first.
Now `newest` and `widest` contain `es`+`t`, 9 times: **`est`**. Then
`lo` and `ow` tie at 7: **`lo`**, and then **`low`**.

b) `lowest` -> `low` + `est`: two tokens, even though the word never
appeared. `newer` -> `n` `e` `w` `e` `r`: five.

c) Merges are greedy by count, and `es`/`est` won the early rounds.
`ne` and `ew` (6 each) just hadn't had their turn after four merges. A
tokeniser is a frozen list of past decisions, not a dictionary. (You
can check all three answers with `BPE("low low low ...", 4)` in the
script; the leading spaces change nothing here.)

</details>

---

## 2. The tax, in shillings and context

An API charges by token. A help-desk summary prompt is 6,000 bytes of
text. With the provider's tokeniser, English averages 4.0 bytes per
token and your users' language averages 1.5.

a) How many tokens is the prompt in each language?
b) The model's context window is 8,192 tokens and you reserve 1,000 for
   the answer. Roughly how many bytes of each language fit?
c) Your monthly bill for English traffic is KES 30,000. The same
   traffic in the other language would cost?

<details>
<summary>Check yourself</summary>

a) English 6,000 / 4.0 = **1,500 tokens**; the other language 6,000 /
1.5 = **4,000 tokens**.

b) 7,192 tokens available: about **28,800 bytes** of English and
**10,800 bytes** of the other language. Same model, a third of the
memory.

c) About 30,000 x 4.0 / 1.5 = **KES 80,000**. Nothing about the task
changed, only the tokeniser's training data. Budget and window
estimates should be measured on your users' real text, not on English
rules of thumb.

</details>

---

## 3. Whose fault is it?

Each team blames the model. Say what the tokeniser did.

a) A form-filling bot works, but adding a space at the end of the
   prompt `"Status: "` makes its answers noticeably worse.
b) A filter blocks token 298 (`·station`) to stop the model talking
   about stations. It still says "Station" and "station" all the time.
c) A product rule limits replies to "200 tokens" so they fit an SMS.
   Some replies are cut off, others are well under 160 characters.
d) The model reliably answers "is 2031 bigger than 1999?" but often
   gets "is 88412 bigger than 8841?" wrong.

<details>
<summary>Check yourself</summary>

a) **A dangling space.** In training, a space almost always arrives
glued to the next word (`·active`). A prompt ending in a bare space
hands the model a token it rarely saw in that position, and asks it to
continue from half a word. Strip trailing spaces from prompts.

b) **One word, many tokens.** `station`, `·Station` and `·STATION` are
all different token sequences (section 4). Filtering by token ID misses
most spellings. Filter text, not IDs.

c) **Tokens aren't characters.** Bytes per token varies with language,
numbers and typos, so a token limit is a loose character limit. If the
hard limit is characters, count characters.

d) **Numbers are chunked by frequency, not place value**:
`[·88][4][12]` against `[·88][41]`. The model can't line up the columns
directly. Digit-level tokenisation (exercise 5) helps, and so does
giving the model a calculator.

</details>

---

## 4. Hands-on: pay the tax back

Spanish paid about three times as many tokens as English. Fix that by
putting Spanish in the training text, and see what it costs English.

1. Before you run anything, predict: if you add the `SPANISH` lines to
   `TRAIN_TEXT` (say, repeated 20 times so they carry some weight) and
   keep 400 merges, what happens to Spanish bytes per token? To
   English?
2. Make the change and rerun section 3. (To be fair, write six *new*
   Spanish sentences to measure on, or the test is in the training
   set.)
3. Now try 600 merges with the mixed corpus. Does English get its
   compression back?

<details>
<summary>What you should see</summary>

On fresh Spanish sentences, bytes per token at 400 merges rises from
1.4 to about 2.4 (on the sentences you trained on it looks even
better, which is why you measure on new ones). English at 400 merges
dips from 4.13 to about 3.97, because some of the fixed merge budget
now goes to Spanish pieces like `·estación` and `·aplicación`. At 600
merges English is back to about 4.1. That's the real trade-off
production tokenisers face: one vocabulary, many languages, and every
merge spent on one is not spent on another. Bigger vocabularies are partly a fairness decision.

</details>

---

## 5. Hands-on: digits, one at a time

Change the pre-tokeniser so every digit is its own word: in `PAT`,
replace ` ?\d+` with ` ?\d`. (The first digit keeps its space.)

1. Rerun section 4. How do `2031`, `8841` and `88412` split now?
2. Rerun section 3. Did English compression change, and why so little?
3. Write two sentences on when you'd accept longer sequences for this.

<details>
<summary>What you should see</summary>

Every number becomes one token per digit (`[·2] [0] [3] [1]`), so the
thousands digit is always four places before the end and the columns
line up. Compression barely moves because digits are a small share of
this text; on invoices, logs or tables the cost would be larger. You'd
accept it whenever the model has to *compute with* numbers (prices,
counts, dates), rather than just copy them, which is why several
recent tokenisers made exactly this choice.

</details>

---

## 6. Optional puzzle: can more data rescue the counter?

In section 5, the letter counter fell to 76% at 1,000 merges, mostly
because nearly half the test words held a token it never saw. Change
`w_tr` from 500 to 5,000 words.

a) Predict the new exact-count accuracy at 1,000 merges.
b) Run it. Then explain why the curve can't reach 100% for big
   vocabularies however much data you add, for this model, and what a
   real LLM has that this model doesn't.

<details>
<summary>Check yourself</summary>

More training words mean far fewer unseen tokens, so accuracy climbs
almost all the way back, to about 99.5%. But look at the words that
still hold a never-seen token: the counter gets only about 30% of them
right. But each new tokeniser merge creates a
token whose spelling must be learned *from examples of that token*.
The vocabulary grows faster than any one token's examples, and there
will always be a long tail of rare tokens with few examples, and new
words built from them. A real LLM sees each token in millions of
contexts and shares structure between tokens through its embeddings,
so the tail is much thinner. Thinner isn't empty. It's the same reason
models still trip on rare names and made-up words.

</details>
