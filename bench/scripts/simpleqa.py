"""SimpleQA helpers. Stdlib only. Run with `python -I`.
  simpleqa.py sample <simple_qa_csv> <ids_json> [seed n]   draw n row indices (default seed 20261031, n 300)"""
import csv, json, random, sys

def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

if __name__ == "__main__" and sys.argv[1] == "sample":
    rows = load(sys.argv[2])
    seed, n = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 4 else (20261031, 300)
    ids = sorted(random.Random(seed).sample(range(len(rows)), n))
    json.dump(ids, open(sys.argv[3], "w")); print("rows", len(rows), "sampled", len(ids))
