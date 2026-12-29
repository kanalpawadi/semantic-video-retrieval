"""Stage 4: index cost, cold start and warm latency on the full query list.

python scripts/benchmark.py --videos videos --queries queries.json --work bench_index --out baseline.json

Warm latency: every query runs --passes times after one warm-up, and no result is cached between
passes. Each query's time covers text encoding, search, reading stored frames, ranking and the
match check, but not model loading. Every step ends by copying its result from the GPU to the CPU,
which waits for the GPU to finish. Cold start is the wall time of a new process answering one query.
"""
import argparse
import json
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from main import answer_queries  # noqa: E402
from vidsearch.encoder import Encoder  # noqa: E402
from vidsearch.index import Index  # noqa: E402
from vidsearch.rerank import Reranker  # noqa: E402
from vidsearch.verify import Verifier  # noqa: E402


def timed_run(*arguments):
    start = time.perf_counter()
    subprocess.run([sys.executable, str(ROOT / "main.py"), *map(str, arguments)], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return round(time.perf_counter() - start, 2)


def summary(seconds):
    ms = np.array(seconds) * 1000
    return {"median_ms": round(float(np.median(ms)), 1),
            "p95_ms": round(float(np.percentile(ms, 95)), 1), "max_ms": round(float(ms.max()), 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--videos", help="build the index first and time it")
    parser.add_argument("--queries", required=True)
    parser.add_argument("--work", required=True, help="index folder to build or reuse")
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    queries = json.loads(Path(args.queries).read_text("utf-8"))
    report = {}
    if args.videos:
        report["index_process_s"] = timed_run("index", "--videos", args.videos, "--out", args.work)
    index = Index(args.work)
    report["manifest"] = index.manifest
    report["index_mb"] = {f.name: round(f.stat().st_size / 1e6, 2)
                          for f in Path(args.work).iterdir()}
    one = Path(args.out).with_suffix(".one.json")
    one.write_text(json.dumps(queries[:1]), "utf-8")
    report["cold_start_s"] = timed_run("search", "--index", args.work, "--queries", one, "--out", one)
    one.unlink()

    encoder = Encoder(index.manifest["model_key"])
    device = encoder.device
    report["device"] = encoder.device_name
    answers, seconds = answer_queries(queries * args.passes, index, encoder,
                                      partial(Reranker, device), partial(Verifier, device))
    count = len(queries)
    passes = [answers[i * count:(i + 1) * count] for i in range(args.passes)]
    report["warm"] = {"queries": count, "passes": args.passes, **summary(seconds),
                      "median_ms_per_pass": [summary(seconds[i * count:(i + 1) * count])["median_ms"]
                                             for i in range(args.passes)],
                      "same_answers_every_pass": all(p == passes[0] for p in passes)}
    rejected = [a["status"] == "NOT_FOUND" for a in answers]
    for name, wanted in (("found", False), ("not_found", True)):
        part = [s for s, r in zip(seconds, rejected) if r == wanted]
        if part:
            report["warm"][name] = summary(part)
    Path(args.out).write_text(json.dumps(report, indent=1), "utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
