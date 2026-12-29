# Agent log

Agent: Claude Code (Claude Opus 5.6). It wrote the code, the evaluation labels and these notes
under my direction.

## Stage 1

**Instruction.** Build the Stage 1 baseline: index each video once, answer the questions from the
saved index, and measure the choices.

**Check.** The agent's first version removed words such as "Find" and "Show" from questions,
assuming this would help CLIP. We compared both versions on 12 labelled questions: 9/12 hits each
way, AUC 0.916 with the step and 0.917 without it.

**Decision.** Removed the step. It added code and gave no measured benefit.

Other checks: 4 automated tests; the full run repeated on renamed videos with new questions, to
confirm nothing depends on the supplied names; every supplied answer inspected on the contact sheet.

## Stage 2

**Instruction.** Run the frozen baseline on all four videos, explain one miss, predict the effect of
one change, then build and measure it.

**Check.** The agent predicted that a fixed grid of crops would fix Q11. Measured on 20 questions, the
grid helped CLIP but left Q11 wrong, with the first correct frame ranked 72nd.

**Decision.** Rejected the grid as the solution and tried crops around motion instead. They fixed Q11
with about a quarter of the crops, and held-out questions improved from 6/10 to 8/10.

**Second instruction.** Try to fix the two action questions, Q12 and Q13.

**Check.** In a first experiment, a yes/no checking model fixed Q13. In the real pipeline Q13 was wrong
again, because its frame had dropped just outside the shortlist.

**Decision.** Did not lengthen the shortlist to rescue Q13, because that broke Q05. Chose the setting
that was best or tied at every shortlist size. It fixes Q12 and held-out H08, and Q13 stays wrong.

Other checks:
- The new test first failed because its synthetic distractor was redder than the target. The scene was
  corrected, and the test still asserts that whole-frame search fails on it.
- The evidence sheet showed that Q05 is correct partly by luck, so the notes say so.

## Stage 3

**Instruction.** Add a way to reject questions with no matching evidence, choose its rule on a
labelled calibration set, and score it once on questions that were kept apart.

**Check.** The first full version gave the right answers, but its memory use was measured too: 3.7 GB
on a 4 GB card, with three models loaded. A larger batch filled the card and slowed to a crawl.

**Decision.** Changed the design to run one model at a time. Peak memory fell to 1.8 GB and all
answers stayed the same.

Other checks:
- A new test failed and exposed a real bug: equal scores were ordered arbitrarily. Fixed.
- The two genuine matches that were lost were traced to their causes instead of moving the threshold
  to rescue them.
- The frames of the rejected questions were inspected by eye, and rejection was run in a clean
  CPU-only installation.

## Stage 4

**Instruction.** Speed up indexing by running video reading and image work in parallel, with
identical answers.

**Check.** The agent's first version read two videos side by side. The index was identical, but the
time only fell from 37.9 to 27.5 s. Timed separately, the processor work took 10.7 s and the GPU work
10.6 s, so the GPU was still waiting: reading two videos at once delays the first finished one.

**Decision.** Changed the suggestion to one background reader that goes through the videos in order.
That took about 16 s, and the index is still identical byte for byte.

**Second instruction.** Use the order of events in questions with "before" and "after".

**Check.** The agent wrote 9 practice and 9 held-out questions before building anything. It then
suggested letting Qwen3.5 rank these questions. It improved practice from 6 to 7 of 9 and also fixed
the public question Q22, but the held-out score stayed at 5 of 9.

**Decision.** Rejected it, because the held-out questions were meant to decide. It also let a false
match through and made these questions slower. Keeping it for Q22 would have been tuning to the test.

Other checks:
- An interrupted timing run left a half-built index. It has no manifest, so search refuses it.
- The saved public answers still came from the rejected idea at that point. They were made again with
  the final code.
- One repeated timing overlapped with another job, so it was thrown away and repeated alone.
- The final code answered 5 of 5 questions on a small collection with other file names, sizes and frame
  rates and a broken file, and it ran in a clean installation without a GPU.
