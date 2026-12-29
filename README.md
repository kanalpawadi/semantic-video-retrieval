# Semantic video retrieval

Finds the moment in a folder of silent videos that best matches a plain-English question.
Built for the AI2SEE computer vision assessment. Current state: **Stage 2, small details**.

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
where indexing is about 13 times slower (roughly 1.8 s per second of video). The first run downloads
the SigLIP 2 weights (1.5 GB) and, with a GPU, SmolVLM2 (2 GB) from Hugging Face.

## Use

```
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

`index` reads each video once and saves the result. `search` is a separate process that
reads only the saved index and never opens the videos.

```json
[{"id": "Q02", "status": "FOUND", "video_id": "V2", "time_s": 19.0, "score": 1.8303}]
```

- `video_id` is the file name without its suffix.
- `time_s` is seconds from the start of the supplied file.
- `score` ranks frames for one question; higher is better. It is **not** a probability, and values
  from different questions are not comparable. With the second pass it is the sum of two standardised
  signals over the top 10 frames. Without it, it is the mean of two cosine similarities.
- `status` is always `FOUND` for now: this baseline cannot say "no match".

## How it works

1. Sample 2 frames per second, keeping each frame's own timestamp.
2. Estimate the empty scene as the median of the sampled frames, and cut a square crop around
   each region that differs from it: mostly people and vehicles.
3. Encode the whole frame and its crops with SigLIP 2 (ViT-B/16, 224 pixels) and save the vectors.
4. Encode the question. Score each frame as the mean of its whole-frame similarity and its best
   crop's similarity.
5. With a GPU, show the top 10 frames to a small vision-language model (SmolVLM2-500M), ask whether
   each matches the question, and add its answer to the score. Return the highest.

Step 5 takes about 0.5 s per question. Use `--rerank off` on `search` for 7 ms answers, or
`--rerank on` to force it on a CPU (about 13 s per question).

The Stage 1 baseline is still available with `--model clip-b32 --views whole` on `index`.

Reasons, measurements and failures: [NOTES.md](NOTES.md). History: [CHANGELOG.md](CHANGELOG.md).
Agent use: [AGENT_LOG.md](AGENT_LOG.md).

## Results and checks

- Stage 2: [answers before](results/stage2/answers_before.json) and
  [after](results/stage2/answers_after.json), [top 3 frames before and after](results/stage2/evidence.jpg),
  [contact sheet](results/stage2/contact_sheet.jpg), [prediction](results/stage2/prediction.md)
- Stage 1: [answers](results/stage1_answers.json), [contact sheet](results/stage1_contact_sheet.jpg),
  [experiments](results/stage1_experiments.json), [Q05 diagnosis](results/stage1_q05.json)

```
pip install -r requirements-dev.txt
python -m pytest
python scripts/check_gpu.py
python scripts/compare_indexes.py --videos videos --before baseline_index --after index --rerank \
    --out results/stage2/comparison.json --sheet results/stage2/evidence.jpg --sheet-ids Q11 Q12 Q13
python scripts/evaluate_rerank.py --index index --out results/stage2/rerank_settings.json
python scripts/evaluate_crops.py --videos videos --out results/stage2/crops_clip-b32.json
```

## Credits

Video clips: MEVA dataset, CC BY 4.0, see [CREDIT.txt](CREDIT.txt). The original clips are not in
this repository. Models: [CLIP](https://huggingface.co/openai/clip-vit-base-patch32) (OpenAI) and
[SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-224) (Google) and
[SmolVLM2](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct) (Hugging Face),
loaded with Hugging Face Transformers.
