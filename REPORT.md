# Stage 4 report

Indexing is about 2.3 times faster with an identical result, and questions about event order are now
understood. Correct answers on the 24 public questions rose from 19/24 to 20/24:
[answers.json](results/stage4/answers.json).

## The bottleneck: indexing

In the baseline one thread did everything in turn. A profile of 51 s showed 16 s reading video, 11 s
writing and reading JPEGs, 6 s resizing and only 10 s waiting for the GPU, which was idle otherwise.

Now one background thread reads the videos, up to 8 threads do the image work, and the main thread
feeds the GPU. Results return to their original order first, so the model sees the same batches.

| Same laptop, videos, questions and settings | Baseline | Final |
|---|---|---|
| Indexed frames (whole frames and crops) | 480 (2,903) | 480 (2,903) |
| **Time to build the index** | **36.5 s** | **16.2 s** |
| Index command, including start-up | 54.4 s | 28.5 s |
| Size on disk | 154.4 MB | 154.4 MB |
| Cold start, one question | 24.7 s | 19.5 s |
| Warm median, 3 passes of 24 questions | 981 ms | 790 ms |
| Warm p95 | 2,052 ms | 2,137 ms |

A second run that alternated old and new on a warmer laptop gave 47.9 and 43.1 s against
18.1 and 20.4 s. Times change with heat and power, but it was again 2.4 times faster.

**Quality trade-off: none.** Both indexes are identical byte for byte: vectors, boxes, times and
stored frames. The price is memory, because up to 240 finished frames of about 1.2 MB can wait for the
GPU. Without a GPU the gain is small, since the model then takes most of the time.

**Search was not made faster.** The medians per pass were 1035, 788 and 798 ms before and
1016, 778 and 779 ms after, so I read the differences in the last three rows as noise.

**How it was timed.** One warm-up, then three passes over all 24 questions, each timed on its own. The
time covers text encoding, search, reading stored frames, ranking and the match check, but not model
loading. No result is cached between passes, but the models stay loaded and Windows may cache files.
Each GPU step ends by copying its result to the CPU, which waits for the GPU to finish. Cold start is a
new process that loads the models and answers one question. Hardware: RTX 3050 Laptop 4 GB, i5-12450H,
plugged in.

## Event order

Before, "the bus before the cyclist appears" was searched as one sentence, so frames with a cyclist
scored well. Now the question is split into the wanted event and the other event. A frame scores high
when it shows the wanted event, when the other event is visible earlier ("after") or later ("before")
in the same video, and when the other event is not what the frame itself shows.

| Questions | Stage 3 | Stage 4 |
|---|---|---|
| Public (Q01-Q24) | 19/24 | **20/24** |
| Order questions I practised on | 1/9 | 6/9 |
| **Order questions held out** | 4/9 | **5/9** |

The practice result is optimistic, because it chose the method. The held-out gain is one question, so
event order is improved but not solved. Of the 69 labelled questions from Stage 3, only Q05 changed,
and it is now right.

## Two failures

Frames: [failures.jpg](results/stage4/failures.jpg).

**Q22, wrong moment.** *"Show the bus crossing in front of the orange lift, before the cyclist
appears."* The answer is V2 at 14.0 s, but the bus passes the lift at 17.9-21.9 s. Stage 3 answered
33.0 s, when the cyclist enters, so the order now works, and the search even ranks 20.5 s first. The
ranking model then prefers 14.0 s, where the bus has only just entered. Its yes/no scores differ very
little (-0.6 against -0.9), but they are rescaled to a fixed spread for each question, which turns a
tiny difference into a deciding vote.

**Q23, wrongly rejected.** *"After bending down over a black bag, show the customer upright again with
the bag on their shoulder at the snack table."* The answer is `NOT_FOUND`, but the event is in V4 from
35.9 s. The search ranks 44.0 s first and 8 of its 10 candidates are right. The match check then
rejects them all, with a best score of -2.6 against a limit of -1.5. The cause is the wording: one still
picture cannot show that someone is upright *again*. For "a person with a bag on their shoulder at the
snack table" the same images score up to 5.9. Removing only "again" gives -1.0, which would pass.

Q13 and Q19 are also still wrong. Both describe a brief action.

## A suggestion I rejected

For Q22, the AI agent suggested letting the match-check model rank order questions. That fixed Q22 and
raised practice from 6/9 to 7/9, but held-out questions stayed at 5/9. It also accepted a false match
and made these questions slower. The held-out set was there to decide, so I left it out, although it
would have made the public score 21/24. I also changed a suggestion: reading two videos side by side
took 27.5 s, because it delayed the first finished video and left the GPU waiting.

## Limits

A small collection with other names, sizes and frame rates, a broken file and new wording gave 5 of 5
right answers, but it was cut from the same footage. A moving camera would weaken the crops. Only
"before", "after" and "once" are understood, and a question whose *other* event never happens can still
be answered. Next I would fix the rescaling behind Q22.
