# Semantic video retrieval

Finds the moment in a folder of silent videos that best matches a plain-English question.
Built for the AI2SEE computer vision assessment. Current state: **Stage 1, baseline**.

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

A GPU is used when present; otherwise everything runs on the CPU. The first run downloads
the CLIP weights (605 MB) from Hugging Face.

## Use

```
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

`index` reads each video once and saves the result. `search` is a separate process that
reads only the saved index and never opens the videos.

```json
[{"id": "Q02", "status": "FOUND", "video_id": "V2", "time_s": 19.5, "score": 0.2947}]
```

- `video_id` is the file name without its suffix.
- `time_s` is seconds from the start of the supplied file.
- `score` is the cosine similarity between the question and the frame. It ranks frames for
  one question. It is **not** a probability, and values from different questions are not
  comparable.
- `status` is always `FOUND` for now: this baseline cannot say "no match".

## How it works

1. Sample 2 frames per second, keeping each frame's own timestamp.
2. Resize the whole frame to 224x224 and encode it with CLIP ViT-B/32.
3. Save the vectors, times and video IDs.
4. Encode the question with CLIP and return the frame with the highest cosine similarity.

Reasons, measurements and failures: [NOTES.md](NOTES.md). History: [CHANGELOG.md](CHANGELOG.md).
Agent use: [AGENT_LOG.md](AGENT_LOG.md).

## Results and checks

- [Answers](results/stage1_answers.json) and [contact sheet](results/stage1_contact_sheet.jpg)
- [All 48 experiment settings](results/stage1_experiments.json) and [Q05 diagnosis](results/stage1_q05.json)

```
pip install -r requirements-dev.txt
python -m pytest
python scripts/check_gpu.py
python scripts/evaluate.py --videos videos --out results/stage1_experiments.json
python scripts/diagnose_q05.py --videos videos --out results/stage1_q05.json
```

## Credits

Video clips: MEVA dataset, CC BY 4.0, see [CREDIT.txt](CREDIT.txt). The original clips are not in
this repository. Models: [CLIP](https://huggingface.co/openai/clip-vit-base-patch32) (OpenAI) and
[SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-224) (Google, comparison only),
loaded with Hugging Face Transformers.
