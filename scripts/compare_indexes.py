"""Score two saved indexes on the labelled questions and draw their top frames side by side.

python scripts/compare_indexes.py --videos videos --before old_index --after index \
    --out results/stage2/comparison.json --sheet results/stage2/evidence.jpg --sheet-ids Q05 Q11

Prefix Q = supplied, D = my development questions, H = held out from all choices.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from contact_sheet import frame_at  # noqa: E402
from vidsearch.encoder import Encoder  # noqa: E402
from vidsearch.index import Index  # noqa: E402
from vidsearch.rerank import CANDIDATES, GAP_S, Reranker  # noqa: E402
from vidsearch.video import list_videos  # noqa: E402

W, H = 480, 270


def is_right(label, result):
    return result["video_id"] == label["video_id"] and any(
        low <= result["time_s"] <= high for low, high in label["ranges"])


def text(tile, line, y, scale=0.5, colour=(0, 0, 0), thick=1):
    cv2.putText(tile, line, (6, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


def draw(label, name, results, videos):
    """One row: the top 3 frames, with the best crop outlined."""
    tiles = []
    for rank, result in enumerate(results, 1):
        frame = frame_at(videos[result["video_id"]], result["time_s"])
        if result["best_crop"]:
            left, top, side = result["best_crop"]
            cv2.rectangle(frame, (left, top), (left + side, top + side), (0, 255, 255), 6)
        tile = np.full((H + 28, W, 3), 255, np.uint8)
        tile[:H] = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
        right = is_right(label, result)
        text(tile, f"{label['id']} {name} #{rank}  {result['video_id']} @ {result['time_s']:.1f}s  "
                   f"{result['score']:.3f}  {'correct' if right else 'wrong'}", H + 20,
             colour=(0, 120, 0) if right else (0, 0, 190), thick=2 if rank == 1 else 1)
        tiles.append(tile)
    return np.hstack(tiles)


def main():
    parser = argparse.ArgumentParser()
    for name in ("videos", "before", "after", "out", "sheet"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--labels", default="eval/dev_labels.json")
    parser.add_argument("--rerank", action="store_true", help="use the second pass for --after")
    parser.add_argument("--sheet-ids", nargs="+", required=True)
    args = parser.parse_args()
    labels = json.loads(Path(args.labels).read_text("utf-8"))["queries"]
    found = {}
    for name in ("before", "after"):
        index = Index(getattr(args, name))
        encoder = Encoder(index.manifest["model_key"])
        vectors = encoder.encode_texts([label["text"] for label in labels])
        found[name] = {q["id"]: index.ranked(v, 3) for q, v in zip(labels, vectors)}
        if name == "after" and args.rerank:
            reranker = Reranker(encoder.device)
            found[name] = {q["id"]: reranker.rank(
                index, q["text"], index.ranked(v, CANDIDATES, GAP_S))[:3]
                           for q, v in zip(labels, vectors)}

    report = {"hits": {}, "questions": []}
    for group, meaning in (("Q", "supplied"), ("D", "development"), ("H", "held out")):
        members = [q for q in labels if q["id"].startswith(group)]
        report["hits"][meaning] = {"questions": len(members), **{
            name: sum(is_right(q, found[name][q["id"]][0]) for q in members) for name in found}}
        print(meaning, report["hits"][meaning])
    for q in labels:
        row = {"id": q["id"], **{name: {"correct": is_right(q, found[name][q["id"]][0]),
                                        "top3": found[name][q["id"]]} for name in found}}
        report["questions"].append(row)
        print(q["id"], *(f"{name}: {row[name]['top3'][0]['video_id']}@"
                         f"{row[name]['top3'][0]['time_s']:.1f} {row[name]['correct']}  "
                         for name in found))
    Path(args.out).write_text(json.dumps(report, indent=1), "utf-8")

    videos, rows = list_videos(args.videos), []
    for q in labels:
        if q["id"] in args.sheet_ids:
            title = np.full((34, 3 * W, 3), 235, np.uint8)
            text(title, f"{q['id']}  {q['text']}", 23, 0.62)
            rows += [title] + [draw(q, name, found[name][q["id"]], videos) for name in found]
    cv2.imwrite(args.sheet, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
