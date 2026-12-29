"""Stage 2: how the second pass depends on the number of candidates and its weight.

python scripts/evaluate_rerank.py --index index --out results/stage2/rerank_settings.json
Only Q and D questions are used, because H questions are held out.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_indexes import is_right  # noqa: E402
from vidsearch import rerank  # noqa: E402
from vidsearch.encoder import Encoder  # noqa: E402
from vidsearch.index import Index  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--index", required=True)
parser.add_argument("--labels", default="eval/dev_labels.json")
parser.add_argument("--out", required=True)
args = parser.parse_args()
labels = [q for q in json.loads(Path(args.labels).read_text("utf-8"))["queries"]
          if q["id"][0] != "H"]
index = Index(args.index)
encoder = Encoder(index.manifest["model_key"])
checker = rerank.Reranker(encoder.device)
found = []
for q, vector in zip(labels, encoder.encode_texts([q["text"] for q in labels])):
    candidates = index.ranked(vector, 40, rerank.GAP_S)
    images = [rerank.candidate_image(index.frame_image(c["frame"]), c["best_crop"])
              for c in candidates]
    found.append((q["id"], np.array([c["score"] for c in candidates]),
                  checker.ask(q["text"], images), [is_right(q, c) for c in candidates]))
rows = []
for count in (10, 20, 30, 40):
    for weight in (0, 1, 2, 3):
        rerank.WEIGHT = weight
        missed = [name for name, similarity, answers, right in found
                  if not right[int(rerank.combine(similarity[:count], answers[:count]).argmax())]]
        rows.append({"candidates": count, "weight": weight, "questions": len(labels),
                     "hits": len(labels) - len(missed), "missed": missed})
        print(rows[-1])
first = {name: next((i + 1 for i, ok in enumerate(right) if ok), None)
         for name, _, _, right in found}
print("rank of first correct candidate", first)
Path(args.out).write_text(json.dumps({"rows": rows, "first_correct_rank": first}, indent=1), "utf-8")
