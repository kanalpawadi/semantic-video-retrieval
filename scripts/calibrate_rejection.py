"""Stage 3: choose the rejection rule and threshold on the calibration questions only.

python scripts/calibrate_rejection.py --index index --out results/stage3/calibration.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_indexes import is_right  # noqa: E402
from vidsearch.encoder import Encoder  # noqa: E402
from vidsearch.index import Index  # noqa: E402
from vidsearch.rerank import CANDIDATES, GAP_S, Reranker, image_of  # noqa: E402
from vidsearch.verify import Verifier  # noqa: E402

# Each rule turns the ranked candidates' odds into the position to return, or None.
RULES = {
    "any candidate passes, return the best ranked": lambda o, t: 0 if o.max() >= t else None,
    "return the best ranked that passes": lambda o, t: (int(np.argmax(o >= t))
                                                        if o.max() >= t else None),
    "only the best ranked is checked": lambda o, t: 0 if o[0] >= t else None,
}
THRESHOLDS = [-5, -4, -3, -2.5, -2, -1.5, -1, -0.5, 0, 0.5, 1, 2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", required=True)
    parser.add_argument("--labels", default="eval/rejection_labels.json")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    labels = [q for q in json.loads(Path(args.labels).read_text("utf-8"))["queries"]
              if q["split"] == "calibration"]
    index = Index(args.index)
    encoder = Encoder(index.manifest["model_key"])
    device = encoder.device
    found = [index.ranked(v, CANDIDATES, GAP_S)
             for v in encoder.encode_texts([q["text"] for q in labels])]
    present = np.array([not q["absent"] for q in labels])
    scores = np.array([f[0]["score"] for f in found])
    similarity_only = {
        "auc": round(float((scores[present][:, None] > scores[~present]).mean()), 3),
        "best_possible": int(max(((scores >= t) == present).sum() for t in scores))}
    print("threshold on similarity alone:", similarity_only)
    del encoder
    checker = Reranker(device)
    found = [checker.rank(index, q["text"], f) for q, f in zip(labels, found)]
    del checker
    torch.cuda.empty_cache()
    verifier = Verifier(device)
    odds = [verifier.ask(q["text"], [image_of(index, c) for c in f])
            for q, f in zip(labels, found)]

    rows = []
    for name, rule in RULES.items():
        for threshold in THRESHOLDS:
            lost, false, wrong = [], [], []
            for q, candidates, o in zip(labels, found, odds):
                position = rule(o, threshold)
                if q["absent"]:
                    false += [q["id"]] if position is not None else []
                elif position is None:
                    lost.append(q["id"])
                elif not is_right(q, candidates[position]):
                    wrong.append(q["id"])
            right = len(labels) - len(lost) - len(false) - len(wrong)
            rows.append({"rule": name, "threshold": threshold, "right": right,
                         "questions": len(labels), "genuine_lost": lost, "false_matches": false,
                         "wrong_moment": wrong})
            print(f"{name:46} {threshold:5} {right}/{len(labels)} lost {lost} false {false} "
                  f"wrong {wrong}")
    best = {q["id"]: round(float(o.max()), 2) for q, o in zip(labels, odds)}
    print(best)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"similarity_only": similarity_only, "rows": rows, "highest_odds": best}, indent=1), "utf-8")


if __name__ == "__main__":
    main()
