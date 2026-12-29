"""Score answer files from main.py, including NOT_FOUND, against labels checked by eye.

python scripts/score_answers.py --write-queries all_queries.json
python scripts/score_answers.py --answers before.json after.json --out results/stage3/scores.json

Groups: supplied = Q01-Q20, calibration = questions used to choose the rejection rule,
test = questions never used to choose it (this includes Q14-Q20).
"""
import argparse
import json
from pathlib import Path


def outcome(label, answer):
    if label["absent"]:
        return "correctly rejected" if answer["status"] == "NOT_FOUND" else "false match"
    if answer["status"] == "NOT_FOUND":
        return "genuine match lost"
    right = answer["video_id"] == label["video_id"] and any(
        low <= answer["time_s"] <= high for low, high in label["ranges"])
    return "correct moment" if right else "wrong moment"


GOOD = {"correctly rejected", "correct moment"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", default="eval/rejection_labels.json")
    parser.add_argument("--write-queries")
    parser.add_argument("--answers", nargs="*", default=[])
    parser.add_argument("--out")
    parser.add_argument("--list", action="store_true", help="print every question")
    args = parser.parse_args()
    labels = json.loads(Path(args.labels).read_text("utf-8"))["queries"]
    if args.write_queries:
        queries = [{"id": q["id"], "text": q["text"]} for q in labels]
        Path(args.write_queries).write_text(json.dumps(queries, indent=1), "utf-8")
    groups = {
        "supplied": lambda q: q["id"].startswith("Q"),
        "calibration": lambda q: q["split"] == "calibration",
        "test": lambda q: q["split"] == "test",
    }
    report = {}
    for path in args.answers:
        answers = {a["id"]: a for a in json.loads(Path(path).read_text("utf-8"))}
        results = {q["id"]: outcome(q, answers[q["id"]]) for q in labels if q["id"] in answers}
        report[Path(path).stem] = {"groups": {}, "questions": results}
        for name, belongs in groups.items():
            counts = {}
            for q in labels:
                if belongs(q) and q["id"] in results:
                    counts[results[q["id"]]] = counts.get(results[q["id"]], 0) + 1
            if counts:
                right, total = sum(counts.get(g, 0) for g in GOOD), sum(counts.values())
                report[Path(path).stem]["groups"][name] = {"right": right, "total": total, **counts}
                print(f"{Path(path).stem:24} {name:12} {right}/{total}  {counts}")
        if args.list:
            print("   not right:", {i: r for i, r in results.items() if r not in GOOD})
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1), "utf-8")


if __name__ == "__main__":
    main()
