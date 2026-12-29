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
