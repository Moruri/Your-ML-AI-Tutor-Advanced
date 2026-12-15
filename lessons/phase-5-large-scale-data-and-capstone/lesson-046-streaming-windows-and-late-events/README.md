# Lesson 046 - Streaming, windows and late events

**Phase 5 - Large-scale data and the advanced capstone** | Week 5, Day 1 | Tuesday 2026-12-15

> **Goal:** Compute a running aggregate over a stream and handle events
> that arrive out of order.

Time: about 75 minutes to read and run, plus the exercises. Needs only
the standard library, `numpy` and `matplotlib`, downloads nothing, and
the script runs in a couple of seconds on a laptop CPU.

---

Lesson 045's file was big, but it had an end. You could read it twice,
sort it, partition it, and take your time. A stream has no end. Rides
finish all day, every dock sends an event when a bike comes back, and
the question operations wants answered ("how many rides in the last
five minutes, and is any dock dead?") has to be answered **now**,
before all the data is in.

And the data doesn't arrive in order. A phone in a basement sends its
event when it finds signal again, ten minutes late. A dock that loses
its connection keeps a buffer and sends half an hour of events in one
burst when it comes back. So there are two clocks: **event time**, when
the ride actually ended, and **processing time**, when we heard about
it. Most of the hard part of streaming is the gap between them. Today
we process one simulated day of Mji Bikes events in the order they
arrive, and build up the machinery real stream processors use for that
gap: windows, watermarks, and a policy for the stragglers.

## How to follow along

Venv active, `python` in the repo root:

```bash
python lessons/phase-5-large-scale-data-and-capstone/lesson-046-streaming-windows-and-late-events/lesson.py
```

It generates the day's events itself and saves `output/streaming.png`.
Everything is seeded, so your numbers should match these.

The stream is simulated: we make the whole day up front, then hand the
events to our code **one at a time, in arrival order**, and the code
only ever looks at the current event and whatever state it chose to
keep. That's the discipline that matters. Because we also have the
whole day in hand, we can compute the true answers and grade every
streaming answer against them, which you can almost never do in
production.

```
The stream
  events in the day                                      -> 5,954
  median delay, event to arrival                         -> 2.0 s
  events more than 1 minute late                         -> 3.7%
  worst delay                                            -> 50 min
  events that arrive behind a later-timed one            -> 699 (12%)
```

Rides from 06:00 to 22:00, with a morning and an evening rush. Most
events arrive about two seconds after they happen. About 4% come from
phones that lost signal and arrive minutes late. The Ngara dock goes
offline from 13:00 to 13:40 and flushes its buffer when it reconnects.
It starts raining at 15:00, and rides get shorter. One event in eight
arrives behind an event that happened after it: out of order is the
normal case, not the exception.

## 1. Running aggregates

The simplest streaming question is a running summary of everything so
far: the mean and spread of ride length. Lesson 045's exercise 4 merged
variances chunk by chunk; **Welford's algorithm** is the same idea one
value at a time. It keeps three numbers (count, mean, and M2, the sum
of squared deviations) and updates them per event:

```python
d = x - mean
mean += d / n
m2 += d * (x - mean)
```

```
  Welford mean and std, one pass, 3 numbers of state     -> 14.2408  10.1216
  numpy on the whole array                               -> 14.2408  10.1216
```

Identical, without storing a single ride. And the arrival order doesn't
matter: a count, a sum or a variance of everything comes out the same
whatever order the events arrive in. Out-of-order data can't hurt it.

Questions about **time** are different. "What's a typical ride
*lately*?" is an exponentially weighted mean, where each event's weight
halves every 20 minutes of event time. Run it in arrival order and in
true event order:

```
  typical ride lately, at 14:00: arrival | event order   -> 16.22 | 16.82 min
  typical ride lately, at 15:30: arrival | event order   -> 13.20 | 12.89 min
  typical ride lately, at 17:00: arrival | event order   -> 11.23 | 11.15 min
```

Same events, same formula, different answers. In arrival order, some
of the recent events haven't arrived yet, and the ones that arrive
behind newer ones can't be fitted in properly: you can't decay the past
backwards, so this version simply gives them no weight. Both columns
catch the rain (rides fall from about 16 minutes to 11), but the moment
you ask about *when*, arrival order starts to cost you. The rest of the
lesson is about how much, and what to do.

## 2. Windows

A **window** turns "lately" into something exact. A **tumbling**
window cuts time into fixed slots that don't overlap: rides per five
minutes, 07:45 to 07:50, 07:50 to 07:55, and so on. A **hopping**
window is longer than its step: rides in the 15 minutes from each
five-minute mark, so each event lands in three windows. (A **session**
window has no fixed length; it closes after a gap with no activity.
Exercise 3 points at it.)

With the whole day in hand, here's the truth, by event time:

```
    window start   rides in 5 min (tumbling)   rides in 15 min from here (hopping, step 5)
           07:45                65                                213
           07:50                77                                227
           07:55                71                                213
           08:00                79                                210
           08:05                63                                197
           08:10                68                                207
  tumbling windows in the day                            -> 192
  hopping: each event is counted in                      -> 3 windows
```

Every window is a little counter keyed by its start time, and a
window's start is just `t // size * size`. The question for a stream is
**when to report** each counter, since more events for it might still
be on their way.

## 3. Event time versus processing time

The easy answer: bucket each event by when it **arrived**. When the
clock passes 07:50, report the 07:45 window and move on. No waiting,
one counter of state.

```
  windows where the processing-time count is wrong       -> 71% of 194
  mean absolute error per window, all docks              -> 1.2 rides (a window averages 31)
```

Across the whole network that's mostly small noise: a ride that ended
at 07:49:58 and arrived at 07:50:01 counts in the wrong window. Seven
in ten windows are wrong, but by about 4%. If all you want is a rough
line on a dashboard, processing time is honestly fine.

Now look at one dock through its outage:

```
    Ngara, around its outage    window  event time  processing time
                                 12:50           3                3
                                 12:55           1                1
                                 13:00           1                0   <- 'dock dead?'
                                 13:05           1                0   <- 'dock dead?'
                                 13:10           2                0   <- 'dock dead?'
                                 13:15           2                0   <- 'dock dead?'
                                 13:20           1                0   <- 'dock dead?'
                                 13:25           2                0   <- 'dock dead?'
                                 13:30           3                0   <- 'dock dead?'
                                 13:35           2                0   <- 'dock dead?'
                                 13:40           0               14   <- 'sudden rush?'
                                 13:45           1                1
```

![Ngara's rides per five minutes by event time, processing time and a watermark, and the trade between waiting and completeness](output/streaming.png)

By processing time, nobody returned a bike to Ngara for forty minutes,
and then fourteen people did at once. Neither happened. An alert for
"dock has gone quiet" would have sent a technician; an alert for
"unusual demand" would have sent a van of bikes. The riders were
there the whole time; only the **network** was down. Any decision about
the world (demand, faults, fraud) needs event time.

## 4. Watermarks

So we count by event time, in a streaming way. The problem is knowing
when a window is finished. We can never be *sure* no more events for
07:45 to 07:50 are coming; a phone might find signal tomorrow. So we
guess, with a **watermark**: the latest event time we've seen, minus an
**allowed lateness** L. When the watermark passes the end of a window,
we declare the window complete and report its count. An event that
arrives for a window already reported is **late**.

```python
max_t = max(max_t, e.t)
watermark = max_t - L
if window_end <= watermark: report it
```

L is the dial. Here it is from zero to 45 minutes:

```
          L  complete at first report  windows exact  median wait  95% wait  late events  open windows
        0 s                    96.83%            42%         10 s      36 s          189             1
       10 s                    96.94%            44%         21 s      53 s          182             2
       30 s                    97.14%            45%         40 s      74 s          170             2
      1 min                    97.30%            46%         70 s      98 s          161             2
      5 min                    98.29%            64%        310 s     336 s          102             2
     15 min                    99.36%            82%        910 s     936 s           38             4
     45 min                    99.97%            99%       2710 s    2736 s            2            10
```

**Complete at first report** is the share of all events counted in the
window's first, on-time report. **Wait** is how long after a window
ends its report goes out. **Late events** missed their window's
report. **Open windows** is the most we ever had to hold in memory at
once.

Read it as a price list. With L = 0 we report about ten seconds after
each window ends, and 97% of events are in the report. Each extra
point of completeness costs a lot more waiting: 98.3% at five minutes,
99.4% at fifteen, and only at 45 minutes does nearly everything make
it. That's the long tail of phone delays, and there's no setting that
is both fast and complete. Which point you choose is a product
decision: a live map wants seconds; the daily ride count for the
finance team can wait an hour.

Three details are worth noticing.

- **Out of order isn't the same as late.** 699 events arrived behind a
  newer one, but with L = 0 only 189 were late. Most out-of-order
  events still land in a window that hasn't been reported yet.
- **The wait is never zero**, even with L = 0. The watermark only moves
  when an event arrives, so a window is reported when the first event
  of a *later* window turns up, about ten seconds on average here. At
  three in the morning, with no rides, the last window would never be
  reported at all. Real systems add an idle timeout that advances the
  watermark with the wall clock when a source goes quiet.
- **State stays small.** Even with L = 45 minutes we hold ten windows.
  The watermark is also what lets us **forget**: once a window is
  reported, its counter can go.

## 5. Late events

Suppose we want answers fast, so L = 30 seconds. Then 170 events will
be late. What happens to them is a separate decision, and there are
three honest answers:

```
    strategy                           final counts exact  corrections sent  dropped  windows held
    drop them                                         45%                 0      170             2
    correct for 10 minutes                            75%               111       59             4
    correct for 1 hour                               100%               170        0            14
    correct forever                                  100%               170        0           192
  of the dropped events, from Ngara's outage             -> 12 of 170
  side output: the window that lost the most             -> 07:20, 4 events
```

**Drop them.** The first report is final. Only 45% of the day's
windows end up exactly right, though most are off by one or two. Fine
for a live map, wrong for billing.

**Correct them, for a while.** Report on time, keep each reported
window around for a **grace period**, and send a correction ("07:45 to
07:50 is now 66, not 65") for each late event that arrives within it.
Whoever reads the stream must accept updates. With an hour of grace
every window ends up exactly right, at the cost of 170 corrections and
14 windows held instead of 2. "Correct forever" gets nothing more and
holds every window of the day; on a stream that never ends, that's
memory that grows without limit, which is lesson 045's problem coming
back. A grace period is how you bound it.

**Set them aside.** Whatever is dropped goes to a **side output**: a
separate list or table of late events, counted and kept for a batch job
to reconcile tonight. Never drop silently. If the late count suddenly
jumps, that's a signal in itself (a dock offline, a bad app release),
and you only see it if you counted.

Look back at the Ngara plot. The dashed watermark line (L = 30 s) shows
zeros through most of the outage, just like processing time, because
nearly every Ngara event in those windows arrived after the watermark
had passed (only the last window, 13:35, catches two of its three).
The difference is what happens next: the late events are recognised as
late, filed under the right windows, and with a grace period the
counts are corrected. Event time plus a watermark doesn't make a slow
source fast. It makes sure the record is right in the end, and tells
you which answers were provisional.

This is the model under Apache Flink, Beam, Spark Structured Streaming
and Kafka Streams. The names differ (allowed lateness, grace period,
triggers, retractions), and the three decisions are the same: how long
to wait before the first answer, how long to keep correcting it, and
where the stragglers go.

## What to remember

- Every event has two times: when it happened and when you heard about
  it. Decisions about the world need **event time**.
- Running totals, means and variances don't care about order (Welford
  needs three numbers). Anything about *when* does.
- Windows (tumbling, hopping, session) turn "lately" into counters keyed
  by start time. The hard part is deciding when each one is done.
- A **watermark** (latest event time minus an allowed lateness L)
  decides when to report. Bigger L: more complete, later, more state.
  There's no setting that is both fast and complete.
- Decide what late events do: drop, correct within a **grace period**,
  or send to a **side output**. Bound the state, and never drop
  silently.
- Processing time is fine for a rough dashboard, and dangerous for
  alerts: a network outage looks exactly like a dead dock, then a rush.

## What to do now

1. Run `lesson.py`, open `output/streaming.png`, and find the Ngara
   outage in all three lines.
2. Do the exercises in [`exercises.md`](exercises.md).
3. Next: lesson 047, **Training at a scale you can still debug**:
   sharding a dataset, training in stages, and checkpointing so that a
   crash doesn't throw the work away.
