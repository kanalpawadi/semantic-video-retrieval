"""Stage 4: time indexing one step at a time and in parallel, alternating the two.

python scripts/time_indexing.py --videos videos --work work --out timing.json

The model is loaded and warmed up once, so the times cover only the indexing itself.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import DEFAULT_FPS, DEFAULT_MODEL, DEFAULT_RESIZE  # noqa: E402
from vidsearch.encoder import Encoder  # noqa: E402
from vidsearch.index import WORKERS, build_index  # noqa: E402

parser = argparse.ArgumentParser()
for name in ("--videos", "--work", "--out"):
    parser.add_argument(name, required=True)
parser.add_argument("--repeats", type=int, default=2)
args = parser.parse_args()
encoder = Encoder(DEFAULT_MODEL)
encoder.encode_images([np.zeros((encoder.size, encoder.size, 3), np.uint8)] * 64)
report = {"device": encoder.device_name, "one_at_a_time_s": [], "parallel_s": []}
for _ in range(args.repeats):
    for name, workers in (("one_at_a_time_s", 1), ("parallel_s", WORKERS)):
        manifest = build_index(args.videos, Path(args.work) / name, encoder, DEFAULT_FPS,
                               DEFAULT_RESIZE, workers=workers)
        report[name].append(manifest["indexing_seconds"])
Path(args.out).write_text(json.dumps(report, indent=1), "utf-8")
print(json.dumps(report))
