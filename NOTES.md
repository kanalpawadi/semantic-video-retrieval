# Stage 1 notes

## Measurements

| | |
|---|---|
| Model | `openai/clip-vit-base-patch32` |
| Weights revision | `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` |
| Device | NVIDIA GeForce RTX 3050 Laptop GPU, 4 GB (16-bit weights) |
| Frames processed | 240 (2 clips x 60 s x 2 per second) |
| Index size | 249,408 bytes, plus a small manifest |
| Indexing time | 12.5 s, excluding model loading (17.2 s on the i5-12450H CPU) |
| Warm query latency | median 13.9 ms, max 20.6 ms over 5 queries (18.4 ms median on CPU) |

Latency covers encoding the question and scoring all frames, after one warm-up query. These are
single runs. The GPU encodes about 126 frames/s in isolation, so 240 frames need about 2 s: most
of the indexing time is spent decoding and resizing 1080p video.

## Choices

Tested on 12 questions: the 5 supplied and 7 of my own, with correct time ranges marked by eye
([eval/dev_labels.json](eval/dev_labels.json)). `main.py` never reads these labels. Random guessing
scores 2.5 hits. AUC is the chance that a correct frame outranks a wrong one.

**Sampling: 2 frames per second.** The nearest sample is at most 0.25 s from any moment, and the
shortest event I marked lasts about 1 s. Between 0.5 and 4 per second, hits changed by at most one,
so this set does not prove 2 is best. I kept it as cheap insurance for short events.

**Resizing: whole frame squashed to a square.** CLIP's standard centre crop discards 44% of a 16:9
frame, including people near the edges.

| CLIP, 2 per second | Hits | AUC |
|---|---|---|
| Centre crop (CLIP default) | 8/12 | 0.879 |
| Padding | 9/12 | 0.838 |
| **Squash** | **9/12** | **0.917** |

**Model: CLIP ViT-B/32.** SigLIP 2 B/16 got the same 9/12 with AUC 0.925 against 0.917. That gap is
too small to trust on 12 questions, and its weights are 2.5 times larger.

**No query rewriting.** I expected removing "Find" and "Show" to help. It did not (9/12 both ways,
AUC 0.916 against 0.917), so I removed it.

Twelve questions on two clips is a small set, and settings were chosen on it. Expect lower accuracy
on unseen videos.

## Supplied questions

Q01 to Q04 are correct. Q01 and Q04 are easy: any moment of V1 satisfies them. **Q05 is wrong.**

## Weak result: Q05

*"Show a pedestrian walking left across the foreground after the bus and bicycle are gone."*
The answer is V2 at 19.5 s, which shows the bus. The pedestrian is there at 39-42 s and 46-60 s.

Two possible causes, tested separately and together:

| Top frame | Whole frame | Best of 6 overlapping crops |
|---|---|---|
| Original wording | 17 s, wrong | 32 s, wrong |
| Without "after the bus and bicycle are gone" | 34 s, wrong | **58 s, correct** |

(This test samples 1 frame per second, so the top time differs slightly from the main answer.)

1. **Wording.** CLIP matches the words "bus" and "bicycle" and ignores "after" and "gone".
2. **Size.** The pedestrian is about 40 of 1920 pixels wide, so about 5 pixels at CLIP's input size,
   smaller than one 32-pixel patch.

Only fixing both gave a correct frame. The ranking behind it is still weak (AUC 0.60), and this is
one question, so it supports the explanation without proving it.

## Known limits

- Small people and objects are easily missed (dev questions D01 and D02 also fail).
- Every question gets an answer, even if nothing matches.
- Each frame is scored alone, so direction and order of events are not understood.
