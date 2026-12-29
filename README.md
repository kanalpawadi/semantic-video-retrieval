# Semantic video retrieval

Finds the moment in a folder of silent videos that best matches a plain-English question, or says
that nothing matches.
Built for the AI2SEE computer vision assessment. Current state: **Stage 4, final**.
The two-page summary is in [REPORT.md](REPORT.md).

## Setup

Python 3.10 to 3.13 (tested on 3.10, Windows 11).

```
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, PyPI's PyTorch is CPU-only. For an NVIDIA GPU, run this first:

```
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126
```

A GPU is used when present; otherwise everything runs on the CPU,
where indexing is far slower (roughly 1.8 s per second of video). The first run downloads
the SigLIP 2 (1.5 GB) and Qwen3.5-0.8B (1.7 GB) weights and, with a GPU, SmolVLM2 (2 GB) from
Hugging Face.

## Use

```
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

`index` reads each video once and saves the result. `search` is a separate process that
reads only the saved index and never opens the videos.

```json
[
  {"id": "Q02", "status": "FOUND", "video_id": "V2", "time_s": 19.0, "score": 1.8303},
  {"id": "demo", "status": "NOT_FOUND"}
]
```

- `video_id` is the file name without its suffix.
- `time_s` is seconds from the start of the supplied file.
- `score` ranks frames for one question; higher is better. It is **not** a probability, and values
  from different questions are not comparable. With the second pass it is the sum of two standardised
  signals over the top 10 frames. Without it, it is the mean of two cosine similarities.
- `status` is `NOT_FOUND`, with no other fields, when none of the top 10 frames passes the match
  check. The `score` plays no part in that decision.

## How it works

1. Sample 2 frames per second, keeping each frame's own timestamp.
2. Estimate the empty scene as the median of the sampled frames, and cut a square crop around
   each region that differs from it: mostly people and vehicles.
3. Encode the whole frame and its crops with SigLIP 2 (ViT-B/16, 224 pixels) and save the vectors.
4. Encode the question. Score each frame as the mean of its whole-frame similarity and its best
   crop's similarity. A question about order, such as "show X before Y", is split first: X is what
   gets returned, and Y must appear on the correct side of it in the same video.
5. With a GPU, show the top 10 frames to a small vision-language model (SmolVLM2-500M), ask whether
   each matches the question, and add its answer to the score.
6. Show the same 10 frames, best first, to a second model (Qwen3.5-0.8B) and stop at the first
   "yes". If there is none, answer `NOT_FOUND`. Otherwise return the best frame from step 5.

The models run one after another, so only one is in GPU memory at a time (peak 1.8 GB).
Indexing reads video, resizes images and feeds the encoder at the same time: about 16 s for four
one-minute videos on the RTX 3050 Laptop. `--workers 1` does one thing at a time (about 37 s) and
builds exactly the same index.

| `search` option | Effect | Time per question on the RTX 3050 Laptop | On the CPU |
|---|---|---|---|
| default | steps 4-6 (on a CPU: 4 and 6) | about 0.8 to 1 s, up to 2.5 s | 4 to 38 s |
| `--rerank on` | force step 5 on a CPU | | adds about 13 s |
| `--reject off` | always return the best frame | about 0.5 s | |
| `--reject off --rerank off` | similarity only | about 7 ms | |
| `--event-order off` | treat "before" and "after" as ordinary words | | |

These times exclude loading the models. On battery the laptop limits its GPU, and the default took
about 1.9 s per question, up to 8.3 s.

Earlier versions can still be run: Stage 3 is `search --event-order off`, Stage 2 adds
`--reject off`, and Stage 1 is `index --model clip-b32 --views whole` with
`search --event-order off`.

Reasons, measurements and failures: [REPORT.md](REPORT.md) for Stage 4, [NOTES.md](NOTES.md) for
the earlier stages. History: [CHANGELOG.md](CHANGELOG.md).
Agent use: [AGENT_LOG.md](AGENT_LOG.md).

## Results and checks

- Stage 4: [answers.json](results/stage4/answers.json) for all 24 public questions,
  [answers before](results/stage4/answers_before.json), [scores](results/stage4/scores.json),
  [baseline](results/stage4/benchmark_before.json) and [final](results/stage4/benchmark_after.json)
  measurements, [repeated index timing](results/stage4/index_timing.json),
  [contact sheet](results/stage4/contact_sheet.jpg), [failures](results/stage4/failures.jpg)
- Stage 3: [answers before](results/stage3/answers_before.json) and
  [after](results/stage3/answers_after.json), [scores](results/stage3/scores.json),
  [calibration](results/stage3/calibration.json), [contact sheet](results/stage3/contact_sheet.jpg),
  [best frames of rejected and doubtful questions](results/stage3/rejection_evidence.jpg)
- Stage 2: [answers before](results/stage2/answers_before.json) and
  [after](results/stage2/answers_after.json), [top 3 frames before and after](results/stage2/evidence.jpg),
  [contact sheet](results/stage2/contact_sheet.jpg), [prediction](results/stage2/prediction.md)
- Stage 1: [answers](results/stage1_answers.json), [contact sheet](results/stage1_contact_sheet.jpg),
  [experiments](results/stage1_experiments.json), [Q05 diagnosis](results/stage1_q05.json)

```
pip install -r requirements-dev.txt
python -m pytest
python scripts/check_gpu.py
python scripts/benchmark.py --videos videos --queries queries.json --work bench_index --out benchmark.json
python scripts/time_indexing.py --videos videos --work timing --out timing.json
python scripts/compare_index_files.py timing/one_at_a_time_s timing/parallel_s
python scripts/score_answers.py --labels eval/public_labels.json --answers answers.json --list
python scripts/calibrate_rejection.py --index index --out results/stage3/calibration.json
python scripts/score_answers.py --write-queries all_queries.json
python main.py search --index index --queries all_queries.json --out all_after.json
python scripts/score_answers.py --answers all_after.json --list
python scripts/compare_indexes.py --videos videos --before baseline_index --after index --rerank \
    --out results/stage2/comparison.json --sheet results/stage2/evidence.jpg --sheet-ids Q11 Q12 Q13
python scripts/evaluate_rerank.py --index index --out results/stage2/rerank_settings.json
python scripts/evaluate_crops.py --videos videos --out results/stage2/crops_clip-b32.json
```

## Credits

Video clips: MEVA dataset, CC BY 4.0, see [CREDIT.txt](CREDIT.txt). The original clips are not in
this repository. Models: [CLIP](https://huggingface.co/openai/clip-vit-base-patch32) (OpenAI),
[SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-224) (Google),
[SmolVLM2](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct) (Hugging Face) and
[Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) (Alibaba, Apache 2.0),
loaded with Hugging Face Transformers.
