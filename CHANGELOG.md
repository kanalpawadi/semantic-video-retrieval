# Changelog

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
