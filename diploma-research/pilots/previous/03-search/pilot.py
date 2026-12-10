"""KazQAD validation pilot. Run with --download once to fetch the pinned inputs."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import platform
import random
import re
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
FOLD = str.maketrans(CFG["fold_from"], CFG["fold_to"])
WORDS = re.compile(r"[^\W_]+", re.UNICODE)


def put_csv(path, items):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        out = csv.DictWriter(f, fieldnames=items[0].keys())
        out.writeheader()
        out.writerows(items)


def inputs():
    root = "https://raw.githubusercontent.com/IS2AI/KazQAD/" + CFG["data_revision"] + "/data/information-retrieval/"
    for s in ("train", "validation"):
        yield root + "qrels/kazqad-qrels-v1.0-" + s + ".tsv"
        yield root + "topics/kazqad-topics-v1.0-kk-" + s + ".tsv"
    for k in (1, 2, 3):
        yield root + f"corpus/kazqad-corpus-v1.0-kk-part-{k}.jsonl.gz"
    model = "https://huggingface.co/Xenova/multilingual-e5-small/resolve/" + CFG["model_revision"]
    yield model + "/onnx/model_quantized.onnx"
    yield model + "/tokenizer.json"


def judgments(data, split):
    qfile = data / f"kazqad-topics-v1.0-kk-{split}.tsv"
    topics = dict(csv.reader(qfile.open(encoding="utf-8"), delimiter="\t"))
    rel = defaultdict(dict)
    with (data / f"kazqad-qrels-v1.0-{split}.tsv").open(encoding="utf-8") as f:
        for q, _, d, rating in csv.reader(f, delimiter="\t"):
            rel[q][d] = int(rating)
    return topics, rel


def select_index(data, labeled):
    must = {d for docs in labeled.values() for d in docs}
    articles = {d.split("_")[0] for d in must}
    rng = random.Random(CFG["seed"])
    keep, related, reservoir = {}, [], []
    counts = Counter()
    for path in sorted(data.glob("kazqad-corpus-v1.0-kk-part-*.jsonl.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                counts["corpus_rows"] += 1
                d = row["docid"]
                title = (row["title"] or "").strip()
                body = (row["text"] or "").strip()
                counts["blank_titles"] += int(not title)
                counts["blank_bodies"] += int(not body)
                item = (d, title, body)
                if d in must:
                    keep[d] = item
                elif len(WORDS.findall(body[:250])) < 5:
                    counts["short_distractors_skipped"] += 1
                elif d.split("_")[0] in articles:
                    related.append(item)
                else:
                    counts["random_pool"] += 1
                    if len(reservoir) < CFG["index_size"]:
                        reservoir.append(item)
                    else:
                        j = rng.randrange(counts["random_pool"])
                        if j < len(reservoir):
                            reservoir[j] = item
    assert set(keep) == must, "Corpus does not contain all judged documents"
    same_page = rng.sample(related, min(len(related), CFG["max_thematic_distractors"]))
    background = rng.sample(reservoir, CFG["index_size"] - len(same_page) - len(keep))
    docs = sorted(list(keep.values()) + same_page + background)
    assert len(set(row[0] for row in docs)) == len(docs) == CFG["index_size"]
    counts.update(judged_in_index=len(keep), same_article_sample=len(same_page), random_sample=len(background))
    return docs, counts


class BM25:
    def __init__(self, texts, fold=False):
        self.fold = fold
        self.postings = defaultdict(list)
        self.lengths = []
        for i, t in enumerate(texts):
            words = self.tokens(t)
            self.lengths.append(len(words))
            for word, tf in Counter(words).items():
                self.postings[word].append((i, tf))
        self.avg = np.mean(self.lengths)

    def tokens(self, text):
        text = text.lower()
        return WORDS.findall(text.translate(FOLD) if self.fold else text)

    def score(self, text):
        n = len(self.lengths)
        scores = np.zeros(n)
        k, b = CFG["bm25_k1"], CFG["bm25_b"]
        for word in sorted(set(self.tokens(text))):
            entries = self.postings.get(word, [])
            idf = math.log1p((n - len(entries) + 0.5) / (len(entries) + 0.5))
            for i, tf in entries:
                scores[i] += idf * tf * (k + 1) / (tf + k * (1 - b + b * self.lengths[i] / self.avg))
        return scores


def transpose_one(text):
    words = list(WORDS.finditer(text))
    eligible = [w for w in words if len(w[0]) >= 5]
    if eligible:
        w = max(eligible, key=lambda m: len(m[0]))
        for i in range(w.start()+1, w.end()-2):
            if text[i] != text[i+1]:
                return text[:i] + text[i+1] + text[i] + text[i+2:]
    return text


def dense_embeddings(data, documents, queries):
    import onnxruntime as ort
    import tokenizers
    tok = tokenizers.Tokenizer.from_file(str(data / "tokenizer.json"))
    tok.enable_truncation(max_length=CFG["max_tokens"])
    tok.enable_padding(pad_id=1, pad_token="<pad>")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = CFG["cpu_threads"]
    opts.inter_op_num_threads = 1
    model = ort.InferenceSession(str(data / "model_quantized.onnx"), opts, providers=["CPUExecutionProvider"])
    names = {i.name for i in model.get_inputs()}

    def encode(texts):
        result = []
        size = CFG["batch_size"]
        for i in range(0, len(texts), size):
            tokens = tok.encode_batch(texts[i:i+size])
            ids = np.array([t.ids for t in tokens], dtype=np.int64)
            mask = np.array([t.attention_mask for t in tokens], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in names:
                feed["token_type_ids"] = np.zeros_like(ids)
            hidden = model.run(None, feed)[0]
            emb = (hidden * mask[..., None]).sum(axis=1) / mask.sum(axis=1)[:, None]
            result.append(emb / np.linalg.norm(emb, axis=1)[:, None])
        return np.concatenate(result).astype(np.float32)

    p = encode(["passage: " + t for t in documents])
    q = encode(["query: " + t for t in queries])
    return q @ p.T, {"onnxruntime": ort.__version__, "tokenizers": tokenizers.__version__}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=HERE)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--lexical-only", action="store_true", help="Run the two BM25 controls without the encoder")
    args = ap.parse_args()
    args.data.mkdir(exist_ok=True, parents=True)
    args.out.mkdir(exist_ok=True, parents=True)
    started = time.perf_counter()
    hashes = {}
    for url in inputs():
        if args.lexical_only and "huggingface.co" in url:
            continue
        path = args.data / url.rsplit("/", 1)[-1]
        if args.download and (not path.exists() or path.stat().st_size == 0):
            tmp = path.with_suffix(path.suffix + ".partial")
            urllib.request.urlretrieve(url, tmp)
            os.replace(tmp, path)
        with path.open("rb") as f:
            hashes[path.name] = hashlib.file_digest(f, "sha256").hexdigest()
    train_q, train_r = judgments(args.data, "train")
    topics, qrels = judgments(args.data, "validation")
    train_pos = {d for docs in train_r.values() for d, y in docs.items() if y > 0}
    eligible = sorted(q for q, docs in qrels.items() if q in topics and topics[q].strip()
                      and any(y > 0 for y in docs.values()) and not any(d in train_pos for d,y in docs.items() if y > 0))
    selected = sorted(random.Random(CFG["seed"]).sample(eligible, CFG["questions"]))
    docs, stats = select_index(args.data, {q: qrels[q] for q in selected})
    with (args.data / "selected_documents.jsonl").open("w", encoding="utf-8") as f:
        for d,title,body in docs:
            f.write(json.dumps(dict(docid=d,title=title,text=body),ensure_ascii=False)+"\n")
    docids = [d for d, _, _ in docs]
    text = [" ".join((title + " " + body).split()) for _, title, body in docs]
    variants = ("original", "folded_input", "transposition")
    qs = [(q, v, t) for q in selected for v,t in zip(variants, (
        topics[q].lower(), topics[q].lower().translate(FOLD), transpose_one(topics[q].lower())))]
    plain, folded = BM25(text), BM25(text, True)
    scores, versions = (None, {}) if args.lexical_only else dense_embeddings(args.data, text, [s for _,_,s in qs])
    records, candidates = [], []
    for j, (q, variant, query) in enumerate(qs):
        methods = [("BM25", plain.score(query)), ("BM25-fold", folded.score(query))]
        if scores is not None:
            methods.append(("E5-small", scores[j]))
        for method, score in methods:
            rank = np.argsort(-score, kind="stable")[:5]
            top = [docids[i] for i in rank]
            hit = int(any(qrels[q].get(d, 0) > 0 for d in top))
            records.append(dict(qid=q, variant=variant, method=method, hit5=hit, query=query,
                                altered=int(query != topics[q].lower()), top5=" ".join(top)))
            for i in rank:
                candidates.append((q, docids[i]))
    put_csv(args.out / "per_query.csv", records)
    put_csv(args.out / "index_ids.csv", [dict(docid=d) for d in docids])
    put_csv(args.out / "candidate_pool.csv",
            [dict(qid=q, docid=d, published_grade=qrels[q].get(d, "unjudged")) for q,d in sorted(set(candidates))])
    rng = np.random.default_rng(CFG["seed"])
    samples = rng.integers(0, len(selected), (CFG["bootstrap_samples"], len(selected)))
    summary = []
    names = ["BM25", "BM25-fold"] if scores is None else ["BM25", "BM25-fold", "E5-small"]
    for name in names:
        original = np.array([r["hit5"] for r in records if r["method"] == name and r["variant"] == "original"])
        for v in variants:
            hits = np.array([r["hit5"] for r in records if r["method"] == name and r["variant"] == v])
            delta = hits - original
            lo, hi = np.quantile(hits[samples].mean(axis=1), [.025,.975])
            dl, dh = np.quantile(delta[samples].mean(axis=1), [.025,.975])
            summary.append(dict(method=name, variant=v, questions=len(hits), hits=hits.sum(), hit5=hits.mean(),
                                ci_low=lo, ci_high=hi, lost=int((delta < 0).sum()), gained=int((delta > 0).sum()),
                                delta=delta.mean(), paired_low=dl, paired_high=dh))
    put_csv(args.out / "metrics.csv", summary)
    fig, ax = plt.subplots(figsize=(8.8,4.5), layout="constrained")
    for j, (name, color) in enumerate(zip(names, ("#476981","#bd661d","#287b64"))):
        rows = [r for r in summary if r["method"] == name]
        p = 100*np.array([r["hit5"] for r in rows])
        e = np.array([p - 100*np.array([r["ci_low"] for r in rows]), 100*np.array([r["ci_high"] for r in rows]) - p])
        ax.errorbar(np.arange(3)+(j-1)*.12,p,yerr=e,fmt="o",capsize=4,label=name,color=color)
    ax.set(xticks=range(3),xticklabels=["Исходный","Замена букв","Перестановка"],ylabel="Попадание в топ-5, % вопросов",xlabel="Вариант поискового запроса",ylim=(0,103))
    ax.set_title("KazQAD · 40 вопросов, индекс из 5 000 абзацев")
    ax.legend(ncols=3,loc="lower center")
    ax.grid(axis="y",alpha=.2)
    fig.savefig(args.out / "hit5.png", dpi=170)
    meta = {"train_questions":len(train_q), "train_pairs":sum(map(len,train_r.values())),
            "validation_questions":len(topics), "validation_pairs":sum(map(len,qrels.values())),
            "eligible":len(eligible), "counts":dict(stats), "queries_changed":{v:sum(r["altered"] for r in records if r["method"]=="BM25" and r["variant"]==v) for v in variants},
            "unique_pooled_q_doc":len(set(candidates)), "cpu":platform.processor(), "hashes":hashes,
            "versions":dict(versions, python=platform.python_version(),numpy=np.__version__,matplotlib=matplotlib.__version__),
            "wall_seconds":round(time.perf_counter()-started,2)}
    (args.out/"run.json").write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding="utf-8")


if __name__ == "__main__":
    main()
