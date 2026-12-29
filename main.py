"""Search a folder of videos with natural language.

python main.py index  --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json

The Stage 1 baseline is still available: index --model clip-b32 --views whole
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

DEFAULT_MODEL = "siglip2-b16"
DEFAULT_FPS = 2.0
DEFAULT_RESIZE = "squash"
DEFAULT_VIEWS = "motion"


def load_queries(path):
    try:
        queries = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as error:
        raise SystemExit(f"error: cannot read queries: {error}")
    if not isinstance(queries, list) or not all(
        isinstance(q, dict) and "id" in q and isinstance(q.get("text"), str) for q in queries
    ):
        raise SystemExit("error: queries must be a JSON array of objects with id and text")
    return queries


def run_index(args):
    from vidsearch.encoder import Encoder
    from vidsearch.index import build_index

    if args.fps <= 0:
        raise SystemExit("error: --fps must be positive")
    manifest = build_index(args.videos, args.out, Encoder(args.model), args.fps, args.resize,
                           args.views)
    print(json.dumps(manifest, indent=2))


def run_search(args):
    from vidsearch.encoder import Encoder
    from vidsearch.index import Index

    queries = load_queries(args.queries)
    index = Index(args.index)
    encoder = Encoder(index.manifest["model_key"])
    encoder.encode_texts(["warm up"])  # first call includes GPU start-up cost
    rerank = args.rerank == "on" or (args.rerank == "auto" and encoder.device == "cuda")
    if rerank and not index.has_frames:
        rerank = False  # a whole-frame index stores no frames to look at
    if rerank:
        from vidsearch.rerank import Reranker
        reranker = Reranker(encoder.device)
        reranker.best(index, "warm up", encoder.encode_texts(["warm up"])[0])
    elif args.rerank == "auto" and index.has_frames:
        print("no GPU: skipping the second pass; add --rerank on for slower, better answers",
              file=sys.stderr)

    answers, latencies = [], []
    for query in queries:
        start = time.perf_counter()
        vector = encoder.encode_texts([query["text"]])[0]
        if rerank:
            video_id, time_s, score = reranker.best(index, query["text"], vector)
        else:
            video_id, time_s, score = index.best(vector)
        latencies.append((time.perf_counter() - start) * 1000)
        answers.append({"id": query["id"], "status": "FOUND", "video_id": video_id,
                        "time_s": round(time_s, 3), "score": round(score, 4)})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(answers, indent=2) + "\n", encoding="utf-8")
    if latencies:
        print(f"{len(answers)} queries on {encoder.device_name}, warm latency "
              f"median {statistics.median(latencies):.1f} ms, max {max(latencies):.1f} ms",
              file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    index = commands.add_parser("index", help="index a folder of videos")
    index.add_argument("--videos", required=True)
    index.add_argument("--out", required=True)
    index.add_argument("--model", default=DEFAULT_MODEL, choices=["clip-b32", "siglip2-b16", "siglip2-b16-512"])
    index.add_argument("--fps", type=float, default=DEFAULT_FPS, help="frames sampled per second")
    index.add_argument("--resize", default=DEFAULT_RESIZE, choices=["crop", "squash", "pad"])
    index.add_argument("--views", default=DEFAULT_VIEWS, choices=["whole", "motion"],
                       help="whole frames only, or also crops around moving things")
    index.set_defaults(run=run_index)

    search = commands.add_parser("search", help="answer queries from a saved index")
    search.add_argument("--index", required=True)
    search.add_argument("--queries", required=True)
    search.add_argument("--out", required=True)
    search.add_argument("--rerank", default="auto", choices=["auto", "on", "off"],
                        help="check the top 10 frames with a second model (auto: only on a GPU)")
    search.set_defaults(run=run_search)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
