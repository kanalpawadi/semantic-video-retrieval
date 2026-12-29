"""Stage 2: compare whole-frame search with a fixed grid of crops (tried, not adopted).

python scripts/evaluate_crops.py --videos videos --model clip-b32 --out results/stage2/crops_clip-b32.json

Views are encoded once at 1 frame per second and cached, so scoring rules can be compared
instantly. H questions are held out and only reported with --held-out.
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import auc, is_correct  # noqa: E402
from vidsearch.encoder import MODELS, Encoder  # noqa: E402
from vidsearch.video import list_videos, resize_frame, sample_frames  # noqa: E402

# Crop grids as (columns, rows, crop width, crop height); sizes are fractions of the frame.
# Neighbours overlap, so an object cut by one crop is usually whole in the next.
CROP_GRIDS = {
    "medium": (3, 2, 1 / 2, 2 / 3),
    "small": (5, 3, 0.29, 0.44),
}


def frame_views(frame, grids=()):
    """Return the whole frame followed by the crops of each named grid."""
    height, width = frame.shape[:2]
    views = [frame]
    for name in grids:
        columns, rows, part_w, part_h = CROP_GRIDS[name]
        w, h = round(width * part_w), round(height * part_h)
        for row in range(rows):
            top = round(row * (height - h) / (rows - 1))
            for column in range(columns):
                left = round(column * (width - w) / (columns - 1))
                views.append(frame[top:top + h, left:left + w])
    return views


VIEWS = {"whole": slice(0, 1), "medium": slice(1, 7), "small": slice(7, 22)}


def read_views(item, size):
    video_id, path = item
    return video_id, [(t, [resize_frame(v, size, "squash")
                           for v in frame_views(f, ("medium", "small"))])
                      for t, f in sample_frames(path, 1)]


def embed(videos, encoder, cache):
    if cache.is_file():
        with np.load(cache) as data:
            return data["ids"], data["times"], data["vectors"]
    ids, times, vectors = [], [], []
    with ThreadPoolExecutor(4) as pool:
        for video_id, frames in pool.map(lambda v: read_views(v, encoder.size),
                                         list_videos(videos).items()):
            flat = [view for _, views in frames for view in views]
            encoded = np.concatenate([encoder.encode_images(flat[i:i + 64])
                                      for i in range(0, len(flat), 64)])
            vectors.append(encoded.reshape(len(frames), -1, encoded.shape[-1]))
            ids += [video_id] * len(frames)
            times += [t for t, _ in frames]
    result = np.array(ids), np.array(times), np.concatenate(vectors)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, ids=result[0], times=result[1], vectors=result[2])
    return result


def scoring_rules(sims):
    """sims: questions x frames x views -> {rule name: questions x frames}"""
    whole = sims[:, :, 0]
    medium = sims[:, :, VIEWS["medium"]].max(axis=2)
    small = sims[:, :, VIEWS["small"]].max(axis=2)
    every = sims.max(axis=2)
    return {
        "whole frame (baseline)": whole,
        "best medium crop": medium,
        "best small crop": small,
        "best of all views": every,
        "whole + best medium": (whole + medium) / 2,
        "whole + best small": (whole + small) / 2,
        "whole + medium + small": (whole + medium + small) / 3,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", required=True)
    parser.add_argument("--model", default="clip-b32", choices=list(MODELS))
    parser.add_argument("--labels", default="eval/dev_labels.json")
    parser.add_argument("--cache", default="cache")
    parser.add_argument("--held-out", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    labels = [q for q in json.loads(Path(args.labels).read_text("utf-8"))["queries"]
              if q["id"].startswith("H") == args.held_out]
    encoder = Encoder(args.model)
    ids, times, vectors = embed(args.videos, encoder, Path(args.cache) / f"{args.model}.npz")
    texts = encoder.encode_texts([label["text"] for label in labels])
    sims = np.einsum("qd,fvd->qfv", texts, vectors)
    correct = np.stack([is_correct(label, ids, times) for label in labels])
    rows = []
    for rule, scores in scoring_rules(sims).items():
        top = scores.argmax(axis=1)
        hit = correct[np.arange(len(labels)), top]
        rows.append({
            "rule": rule, "hits": int(hit.sum()), "questions": len(labels),
            "auc": round(float(np.mean([auc(s, c) for s, c in zip(scores, correct)])), 3),
            "missed": [label["id"] for label, ok in zip(labels, hit) if not ok],
            "top": {label["id"]: f"{ids[t]}@{times[t]:.0f}" for label, t in zip(labels, top)},
        })
        print(f"{args.model:12} {rule:24} {rows[-1]['hits']:2}/{len(labels)}  "
              f"auc {rows[-1]['auc']:.3f}  missed {' '.join(rows[-1]['missed'])}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"model": args.model, "sample_fps": 1, "rows": rows},
                                         indent=1), "utf-8")


if __name__ == "__main__":
    main()
