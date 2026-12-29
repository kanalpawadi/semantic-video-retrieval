"""Draw the chosen frame for every query, labelled with query ID and timestamp.

python scripts/contact_sheet.py --videos videos --queries queries.json \
    --answers answers.json --out contact_sheet.jpg
"""
import argparse
import json
import sys
import textwrap
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vidsearch.video import list_videos  # noqa: E402

WIDTH, HEIGHT, CAPTION, COLUMNS = 640, 360, 84, 2


def frame_at(path, time_s):
    """Decode forward to the timestamp; seeking can land on the wrong frame."""
    capture = cv2.VideoCapture(str(path))
    frame = None
    while capture.grab():
        if capture.get(cv2.CAP_PROP_POS_MSEC) / 1000 >= time_s - 0.002:
            frame = capture.retrieve()[1]
            break
    capture.release()
    if frame is None:
        raise SystemExit(f"error: no frame at {time_s}s in {path}")
    return frame


def main():
    parser = argparse.ArgumentParser()
    for name in ("videos", "queries", "answers", "out"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    videos = list_videos(args.videos)
    texts = {q["id"]: q["text"] for q in json.loads(Path(args.queries).read_text("utf-8-sig"))}

    tiles = []
    for answer in json.loads(Path(args.answers).read_text("utf-8")):
        tile = np.full((HEIGHT + CAPTION, WIDTH, 3), 255, np.uint8)
        title = f"{answer['id']}  {answer['status']}"
        if answer["status"] == "FOUND":
            frame = frame_at(videos[answer["video_id"]], answer["time_s"])
            tile[:HEIGHT] = cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
            title = f"{answer['id']}  {answer['video_id']} @ {answer['time_s']:.2f}s"
            if "score" in answer:
                title += f"  score {answer['score']:.3f}"
        cv2.putText(tile, title, (8, HEIGHT + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)
        for row, line in enumerate(textwrap.wrap(texts[answer["id"]], 72)[:2]):
            cv2.putText(tile, line, (8, HEIGHT + 48 + 22 * row), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (60, 60, 60), 1)
        tiles.append(tile)
    while len(tiles) % COLUMNS:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[i:i + COLUMNS]) for i in range(0, len(tiles), COLUMNS)]
    if not cv2.imwrite(args.out, np.vstack(rows)):
        raise SystemExit(f"error: could not write {args.out}")


if __name__ == "__main__":
    main()
