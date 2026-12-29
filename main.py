"""Search a folder of videos with natural language.

python main.py index  --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json

Earlier versions are still available:
Stage 1: index --model clip-b32 --views whole, then search --event-order off
Stage 2: search --reject off --event-order off
Stage 3: search --event-order off
"""
import argparse
import json
import statistics
import sys
import time
from functools import partial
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
    from vidsearch.index import WORKERS, build_index

    if args.fps <= 0:
        raise SystemExit("error: --fps must be positive")
    workers = WORKERS if args.workers is None else args.workers
    if workers < 1:
        raise SystemExit("error: --workers must be at least 1")
    manifest = build_index(args.videos, args.out, Encoder(args.model), args.fps, args.resize,
                           args.views, workers=workers)
    print(json.dumps(manifest, indent=2))


def release(owner):
    """Free the memory of a model that is no longer needed."""
    import gc
    import torch
    owner.model = None
    gc.collect()
    torch.cuda.empty_cache()


def answer_queries(queries, index, encoder, make_reranker=None, make_verifier=None,
                   event_order=True):
    """Return (answers, seconds per question).

    The passes run one after another over all questions, so that only one model is in memory
    at a time: together they do not fit safely on a 4 GB GPU. Without a verifier the best
    moment is always returned. Loading and warming up a model is not part of the seconds.
    """
    from vidsearch.order import split_order
    from vidsearch.rerank import CANDIDATES, GAP_S, image_of

    seconds = [0.0] * len(queries)
    found = [None] * len(queries)
    matched = [True] * len(queries)

    def run_pass(work, warm_up=True):
        if queries and warm_up:
            work(0)  # the first call includes GPU start-up cost
        for i in range(len(queries)):
            start = time.perf_counter()
            result = work(i)
            seconds[i] += time.perf_counter() - start
            yield i, result

    # "Show X before Y": search for X, and use Y only for its place in time.
    orders = [split_order(q["text"]) if event_order else None for q in queries]
    texts = [order[0] if order else q["text"] for order, q in zip(orders, queries)]
    count = CANDIDATES if make_reranker or make_verifier else 1

    def search(i):
        vector = encoder.encode_texts([texts[i]])[0]
        order = orders[i] and (orders[i][1], encoder.encode_texts([orders[i][2]])[0])
        return index.ranked(vector, count, GAP_S, order)

    for i, candidates in run_pass(search):
        found[i] = candidates
    release(encoder)
    if make_reranker:
        reranker = make_reranker()
        for i, candidates in run_pass(lambda i: reranker.rank(index, texts[i], found[i])):
            found[i] = candidates
        release(reranker)
    if make_verifier:
        verifier = make_verifier()
        for i, result in run_pass(lambda i: verifier.matches(
                texts[i], (image_of(index, c) for c in found[i])), verifier.device == "cuda"):
            matched[i] = result
        release(verifier)

    answers = []
    for query, candidates, match in zip(queries, found, matched):
        if match:
            top = candidates[0]
            answers.append({"id": query["id"], "status": "FOUND", "video_id": top["video_id"],
                            "time_s": round(top["time_s"], 3), "score": round(top["score"], 4)})
        else:
            answers.append({"id": query["id"], "status": "NOT_FOUND"})
    return answers, seconds


def run_search(args):
    from vidsearch.encoder import Encoder
    from vidsearch.index import Index

    start = time.perf_counter()
    queries = load_queries(args.queries)
    index = Index(args.index)
    encoder = Encoder(index.manifest["model_key"])
    device, device_name = encoder.device, encoder.device_name
    make_reranker = make_verifier = None
    if not index.has_frames:  # a whole-frame index stores no frames to look at
        if args.reject == "on" or args.rerank == "on":
            raise SystemExit("error: this index stores no frames; index again with --views motion")
        print("this index stores no frames: every question gets its best moment", file=sys.stderr)
    else:
        if args.rerank == "on" or (args.rerank == "auto" and device == "cuda"):
            from vidsearch.rerank import Reranker
            make_reranker = partial(Reranker, device)
        elif args.rerank == "auto":
            print("no GPU: skipping the ranking pass; add --rerank on for slower, better answers",
                  file=sys.stderr)
        if args.reject != "off":
            from vidsearch.verify import Verifier
            make_verifier = partial(Verifier, device)
            if device != "cuda":
                print("no GPU: the no-match check takes about 3 s per image, up to 10 images per "
                      "question; --reject off skips it", file=sys.stderr)

    answers, seconds = answer_queries(queries, index, encoder, make_reranker, make_verifier,
                                      args.event_order == "on")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(answers, indent=2) + "\n", encoding="utf-8")
    if answers:
        print(f"{len(answers)} queries on {device_name}, warm latency "
              f"median {statistics.median(seconds) * 1000:.1f} ms, "
              f"max {max(seconds) * 1000:.1f} ms; "
              f"{time.perf_counter() - start:.1f} s in total with model loading",
              file=sys.stderr)
        if device == "cuda":
            import torch
            print(f"peak GPU memory {torch.cuda.max_memory_allocated() >> 20} MiB",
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
    index.add_argument("--workers", type=int, help="threads for video and image work (default: "
                       "up to 8); 1 gives the same index, more slowly")
    index.set_defaults(run=run_index)

    search = commands.add_parser("search", help="answer queries from a saved index")
    search.add_argument("--index", required=True)
    search.add_argument("--queries", required=True)
    search.add_argument("--out", required=True)
    search.add_argument("--rerank", default="auto", choices=["auto", "on", "off"],
                        help="check the top 10 frames with a second model (auto: only on a GPU)")
    search.add_argument("--reject", default="auto", choices=["auto", "on", "off"],
                        help="answer NOT_FOUND when no candidate matches (auto: whenever the "
                             "index stores frames); off gives the Stage 2 behaviour")
    search.add_argument("--event-order", default="on", choices=["on", "off"],
                        help='use the order of events in questions such as "X before Y"')
    search.set_defaults(run=run_search)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
