"""Why does Q05 return the bus? Test the wording and the object size separately.

python scripts/diagnose_q05.py --videos data/stage1/videos --out results/stage1_q05.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vidsearch.encoder import Encoder  # noqa: E402
from vidsearch.video import list_videos, resize_frame, sample_frames  # noqa: E402

RANGES = [(39.3, 41.7), (46, 60)]  # pedestrian visible, marked by eye
WORDINGS = {
    "original": "a pedestrian walking left across the foreground after the bus and bicycle are gone.",
    "no bus or bicycle words": "a pedestrian walking left across the foreground.",
}


def tiles(frame):
    """Six overlapping crops, each half the frame wide and two thirds high."""
    height, width = frame.shape[:2]
    h, w = height * 2 // 3, width // 2
    return [frame[y:y + h, x:x + w] for y in (0, height - h) for x in (0, width // 4, width - w)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", required=True)
    parser.add_argument("--model", default="clip-b32")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    encoder = Encoder(args.model)
    ids, times, whole, parts = [], [], [], []
    for video_id, path in list_videos(args.videos).items():
        for time_s, frame in sample_frames(path, 1):
            ids.append(video_id)
            times.append(time_s)
            whole.append(encoder.encode_images([resize_frame(frame, encoder.size, "squash")])[0])
            parts.append(encoder.encode_images(
                [resize_frame(tile, encoder.size, "squash") for tile in tiles(frame)]))
    ids, times = np.array(ids), np.array(times)
    correct = (ids == "V2") & np.any([(times >= a) & (times <= b) for a, b in RANGES], axis=0)
    texts = encoder.encode_texts(list(WORDINGS.values()))
    report = []
    for wording, vector in zip(WORDINGS, texts):
        for view, scores in (("whole frame", np.stack(whole) @ vector),
                             ("6 crops, best", (np.stack(parts) @ vector).max(axis=1))):
            top = int(scores.argmax())
            auc = (scores[correct][:, None] > scores[~correct][None]).mean()
            report.append({"wording": wording, "view": view, "top": f"{ids[top]}@{times[top]:.1f}",
                           "correct": bool(correct[top]), "auc": round(float(auc), 3)})
            print(report[-1])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"model": args.model, "rows": report}, indent=1), "utf-8")


if __name__ == "__main__":
    main()
