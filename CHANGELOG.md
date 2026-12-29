# Changelog

## Stage 3: rejecting questions with no match

- `search` answers `NOT_FOUND` when none of the top 10 frames passes a yes/no check by
  Qwen3.5-0.8B (`--reject`, on by default; `--reject off` gives the Stage 2 behaviour).
- The check never changes which moment is returned.
- The models now run one after another. Holding all three at once peaked at 3.7 GB on a 4 GB GPU.
- Equal scores now always resolve to the earliest frame, as in Stage 1.
- Tried and rejected: a threshold on similarity, SmolVLM2 and InternVL3.5-1B as the checker.
- Added tests for the `NOT_FOUND` format, the early stop and the image patches.

## Stage 2: small details

- Added crops around regions that differ from the background of a fixed camera (`--views motion`).
- Changed the default model from CLIP ViT-B/32 to SigLIP 2 ViT-B/16.
- A frame now scores the mean of its whole-frame and best-crop similarity.
- Added a second pass that shows the top 10 frames to SmolVLM2-500M (`--rerank`, on with a GPU).
- The index now also stores the sampled frames, for the second pass.
- Tried and rejected: a fixed grid of 21 crops, a 512-pixel model, wider motion crops, and X-CLIP.
- Added a test in which a small moving object is missed by whole frames and found by motion crops.
- The index format changed (version 3): rebuild old indexes.

## Stage 1: baseline

- `index` and `search` commands using CLIP ViT-B/32 on whole frames, 2 per second.
- Compared 2 models, 3 resize modes, 4 sampling rates and query cleaning on 12 labelled questions.
- Diagnosed the wrong answer to Q05.
