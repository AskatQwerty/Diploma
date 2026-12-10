"""Additional test after observing the lexical controls. Run after pilot.py."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from pilot import BM25, CFG, HERE, WORDS, put_csv


def correct(text, vocab):
    def restore(match):
        w = match[0]
        if len(w) < 4 or w in vocab:
            return w
        candidates = [w[:i] + w[i+1] + w[i] + w[i+2:] for i in range(len(w)-1)]
        found = [c for c in candidates if c in vocab]
        return max(found, key=lambda c: (len(vocab[c]), c)) if found else w
    return WORDS.sub(restore, text)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--results", type=Path, default=HERE)
    p.add_argument("--out", type=Path, default=HERE)
    args = p.parse_args()
    lines = (args.data/"selected_documents.jsonl").read_text(encoding="utf-8").splitlines()
    docs = [json.loads(s) for s in lines]
    docids = np.array([d["docid"] for d in docs])
    bm = BM25([d["title"]+" "+d["text"] for d in docs], fold=True)
    qrels = set()
    with (args.data/"kazqad-qrels-v1.0-validation.tsv").open(encoding="utf-8") as f:
        for q, _, d, rel in csv.reader(f, delimiter="\t"):
            if int(rel) > 0:
                qrels.add((q,d))
    changes = []
    with (args.results/"per_query.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["method"] != "BM25-fold":
                continue
            qid, query = r["qid"], " ".join(bm.tokens(r["query"]))
            fixed = correct(query, bm.postings)
            top = docids[np.argsort(-bm.score(fixed), kind="stable")[:5]]
            hit = int(any((qid, d) in qrels for d in top))
            changes.append(dict(qid=qid,variant=r["variant"],corrected=fixed,
                                changed=int(query!=fixed),hit5=hit,baseline_hit5=int(r["hit5"]),top5=" ".join(top)))
    put_csv(args.out/"spelling_per_query.csv",changes)
    summary = []
    rng = np.random.default_rng(CFG["seed"])
    for variant in ("original","folded_input","transposition"):
        group = [r for r in changes if r["variant"]==variant]
        hits = np.array([r["hit5"] for r in group])
        paired = hits - np.array([r["baseline_hit5"] for r in group])
        samples = rng.integers(len(group),size=(CFG["bootstrap_samples"],len(group)))
        lo,hi = np.quantile(paired[samples].mean(axis=1),[.025,.975])
        summary.append(dict(variant=variant,questions=len(group),hits=sum(hits),hit5=hits.mean(),
                            rewrites=sum(r["changed"] for r in group),paired_delta=paired.mean(),
                            paired_low=lo,paired_high=hi))
    put_csv(args.out/"spelling_metrics.csv",summary)


if __name__=="__main__":
    main()
