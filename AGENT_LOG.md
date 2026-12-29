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
