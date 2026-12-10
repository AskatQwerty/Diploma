"""Compare saved pilot measurements with fresh outputs produced by the same scripts."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser()
    p.add_argument("--replayed", required=True, type=Path, help="Folder containing one fresh output folder per previous pilot")
    p.add_argument("--out", default=here/"reproduction.csv", type=Path)
    args = p.parse_args()
    files = {"02-ocr": ["metrics.csv", "edits.csv", "paired_intervals.csv"],
             "03-search": ["metrics.csv", "spelling_metrics.csv", "candidate_pool.csv"],
             "04-router": ["ceiling.csv", "validation_pairs.csv"],
             "05-channels": ["metrics.csv", "selection.csv"],
             "06-distill": ["metrics.csv", "diagnostic.csv"]}
    rows = []
    excluded = json.loads((here/"previous/local_output_hashes.json").read_text(encoding="utf-8"))
    for topic, names in files.items():
        for name in names:
            a, b = here/"previous"/topic/name, args.replayed/topic/name
            if a.is_file():
                match = read_rows(a) == read_rows(b)
                count, digest, method = len(read_rows(a)), checksum(a), "CSV values"
            else:
                ref = excluded[topic+"/"+name]
                count, digest, method = ref["rows"], ref["sha256"], "SHA256 of generated local CSV"
                match = (digest == checksum(b))
            rows.append([topic, name, count, method, int(match),digest,checksum(b),""])
    name = "budget_comparison.csv"
    a, b = here/"previous/04-router"/name, args.replayed/"04-router"/name
    original, replay = read_rows(a), read_rows(b)
    keys = ("category", "usd_per_1000", "best_simple")
    assert len(original)==len(replay) and all(all(x[k]==y[k] for k in keys) for x,y in zip(original,replay))
    error = max(abs(float(x["delta_text_pp"])-float(y["delta_text_pp"])) for x,y in zip(original,replay))
    rows.append(["04-router", name, len(original), "same comparison, max abs delta (percentage points)", int(error<0.01),checksum(a),checksum(b),error])
    with args.out.open("w",encoding="utf-8",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["topic","file","rows","check","pass","original_sha256","replay_sha256","max_abs_delta_pp"])
        writer.writerows(rows)
    print(f"{sum(r[4] for r in rows)}/{len(rows)} comparisons passed")


if __name__=="__main__":
    main()
