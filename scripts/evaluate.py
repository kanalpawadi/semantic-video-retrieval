"""Compare models, resize modes, sampling rates and query cleaning on the dev labels.

python scripts/evaluate.py --videos data/stage1/videos --out results/stage1_experiments.json

hits: queries whose top frame lies inside a hand-marked range of the right video.
auc:  chance that a correct frame outranks a wrong one, averaged over queries.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vidsearch.encoder import Encoder  # noqa: E402
from vidsearch.video import list_videos, resize_frame, sample_frames  # noqa: E402

MODES = ["crop", "squash", "pad"]
MAX_FPS = 4

_COMMAND = re.compile(
    r"^\s*(please\s+)?(find|show|locate|identify|retrieve|search for|look for)"
    r"(\s+me)?(\s+(a|the)\s+(moment|frame|clip|scene)\s+(when|where|of|with))?\s+",
    re.IGNORECASE,
)


def clean_query(text):
    """Drop search commands ("Find ...") that describe the request, not the image."""
    cleaned = _COMMAND.sub("", text).strip()
    return cleaned or text.strip()


def is_correct(label, video_ids, times):
    in_range = np.zeros(len(times), bool)
    for low, high in label["ranges"]:
        in_range |= (times >= low) & (times <= high)
    return in_range & (video_ids == label["video_id"])


def auc(scores, correct):
    good, bad = scores[correct], scores[~correct]
    return float((good[:, None] > bad[None, :]).mean()) if len(good) and len(bad) else 1.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", required=True)
    parser.add_argument("--labels", default="eval/dev_labels.json")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))["queries"]

    video_ids, times, images = [], [], {mode: [] for mode in MODES}
    for video_id, path in list_videos(args.videos).items():
        for time_s, frame in sample_frames(path, MAX_FPS):
            video_ids.append(video_id)
            times.append(time_s)
            for mode in MODES:
                images[mode].append(resize_frame(frame, 224, mode))
    video_ids, times = np.array(video_ids), np.array(times)
    correct = np.stack([is_correct(label, video_ids, times) for label in labels])
    chance = correct.mean(axis=1).sum()
    print(f"{len(times)} frames, {len(labels)} queries, random guessing scores {chance:.1f} hits")

    rows = []
    for model_key in ("clip-b32", "siglip2-b16"):
        encoder = Encoder(model_key)
        assert encoder.size == 224
        texts = {
            "raw": encoder.encode_texts([label["text"] for label in labels]),
            "clean": encoder.encode_texts([clean_query(label["text"]) for label in labels]),
        }
        for mode in MODES:
            frames = np.concatenate([encoder.encode_images(images[mode][i:i + 32])
                                     for i in range(0, len(times), 32)])
            for text_mode, vectors in texts.items():
                scores = vectors @ frames.T
                for fps in (0.5, 1, 2, 4):
                    keep = np.isclose(times * fps, np.round(times * fps), atol=0.03 * fps)
                    top = np.where(keep, scores, -np.inf).argmax(axis=1)
                    hit = correct[np.arange(len(labels)), top]
                    rows.append({
                        "model": model_key, "resize": mode, "query": text_mode, "fps": fps,
                        "hits": int(hit.sum()),
                        "auc": round(float(np.mean([auc(s[keep], c[keep])
                                                    for s, c in zip(scores, correct)])), 3),
                        "missed": [label["id"] for label, ok in zip(labels, hit) if not ok],
                        "top": {label["id"]: f"{video_ids[t]}@{times[t]:.2f}"
                                for label, t in zip(labels, top)},
                    })
    rows.sort(key=lambda row: (-row["hits"], -row["auc"]))
    for row in rows:
        print(f"{row['model']:12} {row['resize']:7} {row['query']:6} {row['fps']:>4} fps  "
              f"hits {row['hits']:2}/{len(labels)}  auc {row['auc']:.3f}  missed {row['missed']}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"random_hits": round(float(chance), 2), "rows": rows}, indent=1),
                   encoding="utf-8")


if __name__ == "__main__":
    main()
