"""Score several saved indexes on the labelled questions.

python scripts/ablation.py --indexes a b c --out results/stage2/ablation.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_indexes import is_right  # noqa: E402
from vidsearch.encoder import Encoder  # noqa: E402
from vidsearch.index import Index  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--indexes", nargs="+", required=True)
parser.add_argument("--labels", default="eval/dev_labels.json")
parser.add_argument("--out", required=True)
args = parser.parse_args()
labels = json.loads(Path(args.labels).read_text("utf-8"))["queries"]
rows = []
for folder in args.indexes:
    index = Index(folder)
    encoder = Encoder(index.manifest["model_key"])
    vectors = encoder.encode_texts([q["text"] for q in labels])
    right = {q["id"]: is_right(q, index.ranked(v, 1)[0]) for q, v in zip(labels, vectors)}
    row = {key: index.manifest[key] for key in ("model_key", "views", "encoded_views",
                                                "indexing_seconds", "index_bytes")}
    row |= {group: sum(ok for i, ok in right.items() if i[0] == group) for group in "QDH"}
    row["missed"] = [i for i, ok in right.items() if not ok]
    rows.append(row)
    print(row)
Path(args.out).write_text(json.dumps(rows, indent=1), "utf-8")
