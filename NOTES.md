Stage 4 is described in [REPORT.md](REPORT.md).

# Stage 3 notes

## Result

| Questions | Stage 2 | Stage 3 | False matches rejected | Genuine matches lost |
|---|---|---|---|---|
| Supplied (Q01-Q20) | 14/20 | **17/20** | 4 of 4 | 1 of 16 (Q05) |
| Calibration (used to choose the rule) | 18/36 | 31/36 | 15 of 16 | 2 of 20 (Q05, D06) |
| **Test (never used to choose the rule)** | 11/33 | **30/33** | **19 of 20** | **0 of 13** |

A question counts as right when the returned moment shows the event, or when `NOT_FOUND` is returned
and the event is in none of the videos. Labels were made by eye:
[eval/rejection_labels.json](eval/rejection_labels.json). Per question:
[scores.json](results/stage3/scores.json).

**The seven new questions (Q14-Q20).** Q14, Q16, Q18 and Q20 have no match: there is no cyclist in the
gym, yellow school bus, yellow helmet or red bicycle. All four were false matches before and are now
rejected. Q15 and Q17 are right before and after. Q19 returns the wrong moment before and after.

## The rule

Show the 10 best frames to Qwen3.5-0.8B and ask *"Does this image show the following? ... Answer Yes
or No."* **Answer `NOT_FOUND` only if none of the 10 has log-odds of "Yes" of at least -1.5.**
Otherwise return the Stage 2 answer unchanged. So this step can remove answers but never move them.

## How it was chosen

The split was fixed before any score was computed. Calibration: Q01-Q13, seven older development
questions, and 16 written questions with no match. Many are near misses, such as a birthday cake on a
table that really exists. Test: Q14-Q20, the 10 Stage 2 held-out questions and 16 other questions with
no match.

**Why not a similarity threshold?** Similarity says which frame is closest, not whether it is close
enough. On calibration, even the best threshold chosen with hindsight is right on 24 of 36, and always
answering `FOUND` already gives 20 of 36.

| Signal: highest value over the 10 frames | AUC on calibration |
|---|---|
| Similarity | 0.631 |
| SmolVLM2-500M, already in use for ranking | 0.881 |
| InternVL3.5-1B | 0.922 |
| **Qwen3.5-0.8B** | **0.978** |

AUC is the chance that a genuine question scores above one with no match. The three models were
compared with quick experiments that are not included; the rest is reproduced by
`scripts/calibrate_rejection.py`.

**Threshold.** Every value tested from -3 to -0.5 gives the same 31 of 36
([calibration.json](results/stage3/calibration.json)). The closest calibration questions on either
side score -2.7 and -0.1, so I took a value near the middle. Two stricter rules, which also required
the returned frame itself to pass or moved to the best passing frame, did no better.

## What goes wrong

- **Q05, lost.** The pedestrian is there. For "Show a pedestrian" the same crops score up to 6.8, but
  the model does not confirm "walking left ... after the bus and bicycle are gone" from one still.
- **D06, lost.** The boom lift is parked, so the crops follow moving cars instead of it. On whole
  frames the model scores it above 8. Checking whole frames as well did not help overall: it brought
  back other false matches and doubles the cost.
- **False matches left.** NC11, a birthday cake on the food table, and NT07, a helicopter over the
  parking lot, where one of 10 crops passed.
- **Wrong moments.** Q13, Q19, D02 and H03. The rule cannot fix these, and they are mostly actions.

A threshold of -3 would rescue Q05, but it would accept another false match and sits on the edge of the
data, so I did not move it.

## Limits

- The sets are small. Losing 0 of 13 genuine matches is still compatible with losing about 1 in 5.
- All questions are about the same four cameras. The threshold may shift on other footage.
- The held-out questions H01-H10 had been seen during Stage 2 ranking, but not for rejection.
- The test set was run three times, because the code was changed to save memory. The rule and
  threshold did not change, and neither did any decision.

## Cost

| | Stage 2 | Stage 3 |
|---|---|---|
| Median time per question, GPU | 0.5 s | 1.1 s |
| Slowest question, GPU | 0.7 s | 2.5 s |
| Peak GPU memory | | 1.8 GB |
| Per question on the CPU | | 4 s if the first frame passes, 38 s if rejected |

A rejection is the slowest case, because all 10 frames must be checked. Indexing did not change.

These times vary with the laptop's power state. In two later runs on battery, with the GPU limited to
1,500 of 2,100 MHz, the median was 1.9 s and the slowest question 8.3 s. The longer of the two took
84 s for all 20 questions including model loading. The answers were identical.

# Stage 2 notes

## Result

Top-frame hits on all four videos. Correct time ranges were marked by eye
([eval/dev_labels.json](eval/dev_labels.json)). The held-out questions were written before the
improvement was built and never used to pick a setting. Their scores were seen several times along
the way, so they are a useful check, not a perfectly blind test.

| Questions | Stage 1 baseline | Stage 2 |
|---|---|---|
| Supplied (Q01-Q13) | 6/13 | **12/13** |
| My development questions | 4/7 | 6/7 |
| Held out | 6/10 | **9/10** |

No question that was right became wrong. Full rankings:
[comparison.json](results/stage2/comparison.json). Top 3 frames before and after:
[evidence.jpg](results/stage2/evidence.jpg).

**Regression caused by the new footage.** Q01 and Q04 were correct with two videos, but the unchanged
baseline got them wrong with four, because frames from V3 and V4 outscored V1. Stage 2 fixes both.

## The miss: Q11

*"A person in a black jacket, green shoes and a high bun bending over a bag on the floor."*
The baseline answered V1 at 3.0 s, someone in a dark coat walking. The event is in V4 at 26-35.4 s.
My explanation, written before changing code ([prediction.md](results/stage2/prediction.md)): the
person shrinks to about 15 pixels, half a CLIP patch, so the frame's vector describes a hallway.

**First attempt: my prediction failed.** I added a fixed grid of 21 overlapping crops per frame. CLIP
improved from 10 to 15 of 20 questions, but Q11 was still wrong: its first correct frame ranked 72nd.
Small crops show detail but lose the scene. The same grid slightly hurt SigLIP 2 (14 to 13 of 20).
See `results/stage2/crops_*.json`.

**Second attempt: crop where something changed.** The cameras are fixed, so the median of the sampled
frames is the empty scene. Regions that differ from it are mostly people and vehicles. Each gets a
square crop with some surroundings, about 5 per frame. A frame scores the mean of its whole-frame
similarity (the place) and its best crop's similarity (the detail). With SigLIP 2, Q11 becomes
correct at V4, 28.0 s.

## Actions: a second pass

After that change Q12 (reaching for drinks) and Q13 (getting up) were still wrong. Every development
question had a correct frame among its top 20 candidates, so the problem was ranking, not finding.

| Tried | Outcome |
|---|---|
| Wider crops, 15 combinations | Rejected: none beat the current crops; one fixed Q13 but broke Q05 and Q11 |
| X-CLIP, a video model, on 2-second clips | Rejected: 16/20 fell to 9/20 as its weight grew |
| SmolVLM2-500M asked "Does this image show exactly what is requested?" | **Kept** |

The first two were quick experiments whose scripts are not included. The second pass takes the top 10
frames, crops around each best region with extra surroundings, and adds the model's yes/no log-odds to
the similarity, both standardised over the 10 candidates. Weight 1 was best or tied at every shortlist
size tested ([rerank_settings.json](results/stage2/rerank_settings.json)); weights 2 and 3 broke Q05.

It fixes Q12 and H08 and breaks nothing. That is only 2 of 30 questions, so the evidence is thin.

## What each part contributes

| Model | Views | Q /13 | D /7 | H /10 | Index time | Vectors |
|---|---|---|---|---|---|---|
| CLIP B/32 | whole frame (Stage 1) | 6 | 4 | 6 | 12.2 s | 0.5 MB |
| CLIP B/32 | + motion crops | 8 | 5 | 7 | 25.2 s | 3.0 MB |
| SigLIP 2 B/16 | whole frame | 9 | 5 | 6 | 13.6 s | 0.8 MB |
| SigLIP 2 B/16 | + motion crops | 11 | 6 | 8 | 34.1 s | 4.5 MB |
| **SigLIP 2 B/16** | **+ motion crops + second pass** | **12** | **6** | **9** | **34.1 s** | **4.5 MB** |
| SigLIP 2 B/16, 512 px | whole frame | 7 | 4 | 7 | 20.9 s | 0.8 MB |

Both parts help, and they add up. More pixels alone did not: the 512-pixel model did no better.
At Stage 1 the two models tied on two videos, so I kept the smaller. With four videos SigLIP 2 is
ahead on supplied questions, so I changed that decision.

## Cost

RTX 3050 Laptop GPU, 4 videos of 60 s, single runs.

| | Stage 1 | Stage 2 |
|---|---|---|
| Views encoded | 480 | 2,903 |
| Indexing time | 12.2 s | 34.1 s (about 7 times faster than real time) |
| Indexing time without a GPU (i5-12450H) | not measured on 4 videos | 437.5 s |
| Index size | 0.5 MB | 4.5 MB of vectors, 150 MB of saved frames |
| Peak GPU memory, indexing | 435 MiB | 1,016 MiB |
| Peak process memory, indexing | 1.6 GB | 2.8 GB |
| Warm query latency, median | 6.9 ms | 466 ms (6.9 ms with `--rerank off`) |
| Weights to download | 605 MB | 1.5 GB, plus 2.0 GB for the second pass |

The saved frames let the second pass look at candidates without the original videos. They are larger
than the four videos (103 MB), which is the clearest thing to improve next.

**Without a GPU, indexing is slower than real time** (437.5 s for 240 s of video), because SigLIP 2
encodes six times as many views. Answers were the same except for one near-tie (Q08, both correct).
Query latency on the CPU is 66 ms without the second pass. The second pass takes about 12.6 s per
question there, so it is off by default without a GPU, and answers then match the
first pass (11/13).

## What still fails, and what I do not trust

- **Q13** (getting up from the chair) finds the right person at 1.0 s, still seated. The movement lasts
  about 1.3 s. The checker rated the correct frame (9.5 s) highest of 60 candidates, but similarity
  ranks it only 15th to 23rd. Longer shortlists fixed Q13 and broke Q05.
- **Q12 is fragile.** It is correct at weight 1 with 10 candidates, but not with 20 or at weight 2.
- **Q05 is right partly by luck.** The best crop at 49.5 s is a second bus in the background, not the
  pedestrian. The model still ignores "after ... are gone".
- **Q03 is a loose match.** The cyclist is on the open road with parked cars on both sides.
- Twenty of the 30 questions guided the choices, and I wrote the labels. The held-out score is the
  fairest number here, and it is only 10 questions on the same four videos.
- Motion crops assume a fixed camera. With a moving camera the regions become large and arbitrary,
  and only the whole-frame half of the score stays reliable. Things that never move get no crop.

## Reproducing the baseline

```
python main.py index --videos videos --out baseline_index --model clip-b32 --views whole
```

This gives the Stage 1 scores to within 0.0001. That rounding swaps one near-tie (Q08: 9.5 s against
10.0 s, both correct). Commit `d718a0b` has the original Stage 1 code.

---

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
