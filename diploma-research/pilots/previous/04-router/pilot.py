"""Reproduce the RouterBench pilot using two local, pinned public inputs."""
import argparse
import ast
import collections
import hashlib
import json
import platform
import re
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy import sparse
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from reader import columns

OUT = Path(__file__).resolve().parent
CFG = json.loads((OUT / "config.json").read_text(encoding="utf8"))
NUMBER = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


def norm(text):
    return " ".join(text.lower().split())


def answer_number(text):
    matches = NUMBER.findall(text)
    if matches:
        return float(matches[-1].replace(",", ""))
    return np.nan


def explicit_number(text, question):
    """Post-hoc sensitivity after two currency parsing failures. Never reads gold."""
    boxed = re.findall(r"\\boxed\s*\{\s*([$£€]?\s*[-\d,.]+)\s*\}", text)
    marked = re.findall(r"(?:####\s*|(?:final\s+answer|the\s+answer)\s*(?:is|=|:)\s*)[$£€]?\s*([-+]?\d[\d,]*(?:\.\d+)?)",text,re.I)
    if boxed or marked:
        return answer_number((boxed or marked)[-1])
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+",text) if part.strip()]
    money = re.search(r"\b(?:how much|price|cost|earn|pays?|paid|profit|income|salary|dollars|money)\b",question,re.I)
    asks_count = re.search(r"\bhow many\b",question.rsplit("?",1)[0].split(".")[-1],re.I)
    if sentences and money and not asks_count:
        money_values = re.findall(r"[$£€]\s*([-+]?\d[\d,]*(?:\.\d+)?)",sentences[-1])
        if len(money_values)==1:
            return answer_number(money_values[0])
    return answer_number(text)


def one_answer(value):
    values = ast.literal_eval(value)
    return values[0].strip() if len(values) == 1 and isinstance(values[0], str) else ""


def hash_id(text):
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def load_rows(log, truths, sensitivity=False):
    data = columns(log)
    if hashlib.sha256(truths.read_bytes()).hexdigest() != CFG["gsm_train_sha256"]:
        raise ValueError("Unexpected GSM8K train SHA")
    gsm = {}
    for line in truths.read_text(encoding="utf8").splitlines():
        item = json.loads(line)
        gsm[norm(item["question"])] = float(item["answer"].rsplit("####", 1)[1].strip().replace(",", ""))
    rows = []
    audits = []
    a, b = CFG["cheap"], CFG["strong"]
    cats = [*CFG["train_categories"], CFG["transfer_dev"]]
    for cat in cats:
        indices = np.flatnonzero(data["eval_name"] == cat)
        issues = collections.Counter()
        for i in indices:
            q = ast.literal_eval(data["prompt"][i])[-1].strip()
            if not q:
                issues["missing_question"] += 1
                continue
            if cat != "grade-school-math":
                q = q.split("\nPrint only a single choice", 1)[0]
            ra = one_answer(data[a + "|model_response"][i])
            cb, ca = data[b + "|total_cost"][i], data[a + "|total_cost"][i]
            sa, sb = data[a][i], data[b][i]
            if not (np.isfinite(ca) and np.isfinite(cb) and min(ca, cb) > 0 and np.isfinite(sa) and np.isfinite(sb)):
                issues["missing_cost_score"] += 1
                continue
            if not ra:
                issues["missing_cheap_text"] += 1
                continue
            issues["fractional_pair"] += int(sa not in (0,1) or sb not in (0,1))
            if cat == "grade-school-math":
                rb = one_answer(data[b + "|model_response"][i])
                gold = gsm.get(norm(q))
                if gold is None or not rb:
                    issues["missing_reference_or_strong_text"] += 1
                    continue
                baseline_a,baseline_b = answer_number(ra),answer_number(rb)
                va,vb = (explicit_number(ra,q),explicit_number(rb,q)) if sensitivity else (baseline_a,baseline_b)
                sa = np.isclose(va, gold, rtol=0, atol=1e-8)
                sb = np.isclose(vb, gold, rtol=0, atol=1e-8)
                issues["cheap_label_flips_vs_last_number"] += int(sa != np.isclose(baseline_a,gold,rtol=0,atol=1e-8))
                issues["strong_label_flips_vs_last_number"] += int(sb != np.isclose(baseline_b,gold,rtol=0,atol=1e-8))
                issues["unparsed_cheap"] += int(not np.isfinite(answer_number(ra)))
                issues["unparsed_strong"] += int(not np.isfinite(answer_number(rb)))
            if sa not in (0, 1) or sb not in (0, 1):
                continue
            rows.append(dict(id=data["sample_id"][i], cat=cat, q=q, answer=ra, cheap_score=int(sa), strong_score=int(sb), cheap_cost=ca, strong_cost=cb))
        audits.append(dict(category=cat, source_rows=len(indices), **issues))
    return pd.DataFrame(rows), audits


def remove_duplicates(df):
    # Strip answer options from the stem to group variants of the same context.
    stems = [re.sub(r"\d+(?:\.\d+)?", " NUM ", re.split(r"\n\s*[A1][.)]\s", q, maxsplit=1)[0]).strip() or q for q in df.q]
    m = TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True, token_pattern=r"(?u)\b\w+\b", dtype=np.float32).fit_transform(stems)
    parent = list(range(len(df)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for lo in range(0, len(df), 96):
        sim = (m[lo:lo+96] @ m.T).tocoo()
        for i,j in zip(sim.row[sim.data >= CFG["near_duplicate_cosine"]] + lo, sim.col[sim.data >= CFG["near_duplicate_cosine"]]):
            if i < j:
                parent[root(j)] = root(i)
    df = df.copy()
    df["group"] = [root(i) for i in range(len(df))]
    # Give the transfer category priority if the same question occurs elsewhere.
    df["transfer"] = df.cat == CFG["transfer_dev"]
    df = df.sort_values(["transfer","id"], ascending=[False,True]).drop_duplicates("group").copy()
    df["key"] = [hash_id(norm(q)) for q in df.q]
    df["split"] = ["dev" if t or int(hash_id(str(CFG["seed"])+key),16) % CFG["dev_modulo"] == 0 else "train" for t,key in zip(df.transfer,df.key)]
    return df.reset_index(drop=True)


def dense_features(rows, answer=False):
    result = []
    for r in rows.itertuples():
        q = r.q
        f = [len(q),len(q.split()),len(NUMBER.findall(q)),q.count("\n"),q.count("?")]
        if answer:
            a = r.answer
            f += [len(a),len(a.split()),len(NUMBER.findall(a)),a.count("\n"),a.count("="),a.count("$"),a.count("."),int(bool(re.fullmatch(r"[A-E][.)]?",a)))]
        result.append(np.log1p(f))
    return np.asarray(result)


def transform(fitted, rows, mode):
    qvec, avec, scalq, scala = fitted
    parts = [qvec.transform(rows.q), sparse.csr_matrix(scalq.transform(dense_features(rows)))]
    if mode in ("format","text"):
        parts.append(sparse.csr_matrix(scala.transform(dense_features(rows, True))[:,5:]))
    if mode == "text":
        parts.append(avec.transform(rows.answer))
    return sparse.hstack(parts,format="csr")


def train(rows):
    def vec():
        return TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=CFG["tfidf_max_features"],token_pattern=r"(?u)\b\w+\b",sublinear_tf=True)
    fitted = (vec().fit(rows.q),vec().fit(rows.answer),StandardScaler().fit(dense_features(rows)),StandardScaler().fit(dense_features(rows,True)))
    models = {}
    for mode in ("question","format","text"):
        X = transform(fitted, rows, mode)
        models[mode] = Ridge(alpha=CFG["ridge_alpha"],solver="lsqr").fit(X,rows.strong_score-rows.cheap_score)
    Xq = transform(fitted, rows, "question")
    for key in ["cheap_cost","strong_cost"]:
        models[key] = Ridge(alpha=1,solver="lsqr").fit(Xq,np.log(rows[key]))
    return fitted,models


def operate(rows, fitted, models, seed):
    n = len(rows)
    a,b = rows.cheap_score.to_numpy(),rows.strong_score.to_numpy()
    ca,cb = rows.cheap_cost.to_numpy(),rows.strong_cost.to_numpy()
    t = time.process_time()
    Xq = transform(fitted, rows, "question")
    pred_ca = np.exp(models["cheap_cost"].predict(Xq))
    pred_cb = np.exp(models["strong_cost"].predict(Xq))
    common = time.process_time()-t
    timings = {}
    metrics = []
    per_object = collections.defaultdict(list)
    for mode in ["random","question","format","text","oracle"]:
        cascade = mode in {"format","text","oracle"}
        if mode == "random":
            rank = np.arange(n)
            overhead = 0
        elif mode == "oracle":
            rank = np.where(b>a)[0]
            rank = rank[np.argsort(cb[rank],kind="stable")]
            overhead = 0
        else:
            t = time.process_time()
            X = Xq if mode == "question" else transform(fitted, rows, mode)
            utility = models[mode].predict(X)
            marginal = pred_cb if cascade else np.maximum(1e-7,pred_cb-pred_ca)
            rank = np.argsort(-(utility/marginal),kind="stable")
            timings[mode] = common + time.process_time()-t
            overhead = timings[mode]*CFG["cpu_usd_per_core_hour_assumption"]/3600/n
        for pct in CFG["threshold_percentiles"]:
            use = np.zeros(n,dtype=bool)
            use[rank[:round(pct*len(rank)/100)]] = True
            # For independent random selection integrate over the coin flip analytically.
            switch = np.full(n,pct/100) if mode == "random" else use.astype(float)
            score = a+switch*(b-a)
            cost = ca + overhead + switch*(cb if cascade else cb-ca)
            perf = dict(method=mode,pct=pct,accuracy=score.mean(),usd_per_1000=1000*cost.mean(),strong_fraction=switch.mean(),double_fraction=switch.mean() if cascade else 0,improved=np.sum(switch*(b>a)),harmed=np.sum(switch*(b<a)),n=n)
            metrics.append(perf)
            per_object[mode].append((perf["usd_per_1000"],score,use,cost))
    for name,score,cost in [("always_cheap",a,ca),("always_strong",b,cb)]:
        metrics.append(dict(method=name,pct=100,accuracy=score.mean(),usd_per_1000=1000*cost.mean(),strong_fraction=int(name=="always_strong"),double_fraction=0,improved=int(np.sum(b>a)) if name=="always_strong" else 0,harmed=int(np.sum(b<a)) if name=="always_strong" else 0,n=n))
    return metrics,per_object,timings


def interpolate(curve, budget):
    if budget < curve[0][0]:
        return None
    if budget >= curve[-1][0]:
        return curve[-1][1].astype(float)
    for (c0,p0,_,_), (c1,p1,_,_) in zip(curve,curve[1:]):
        if c0 <= budget <= c1:
            w = (budget-c0)/(c1-c0)
            return p0*(1-w)+p1*w


def run(log,truth,sensitivity=False):
    start = time.perf_counter()
    raw, audits = load_rows(log,truth,sensitivity)
    rows = remove_duplicates(raw)
    fitted,models = train(rows[rows.split=="train"])
    if not sensitivity:
        rows[["id","key","cat","split"]].to_csv(OUT/"split.csv",index=False)
        rows.loc[rows.split=="dev", ["id","cat","cheap_score","strong_score","cheap_cost","strong_cost"]].to_csv(OUT/"validation_pairs.csv",index=False)
    metrics, budgets, desc, clocks = [], [], [], {}
    rng = np.random.default_rng(CFG["seed"])
    for (cat,split),d in rows.groupby(["cat","split"]):
        desc.append(dict(category=cat,split=split,n=len(d),single_choice=int(d.answer.str.fullmatch(r"[A-E][.)]?").sum()),median_cheap_chars=float(d.answer.str.len().median()),improved=int((d.strong_score>d.cheap_score).sum()),harmed=int((d.strong_score<d.cheap_score).sum()),both_right=int(((d.strong_score==1)&(d.cheap_score==1)).sum()),both_wrong=int(((d.strong_score==0)&(d.cheap_score==0)).sum())))
        if split != "dev" or cat not in CFG["budget_usd_per_1000"]:
            continue
        if sensitivity and cat != "grade-school-math":
            continue
        ms,objects,timing = operate(d,fitted,models,CFG["seed"])
        clocks[cat] = timing
        metrics.extend(dict(category=cat,**m) for m in ms)
        boot = rng.integers(0,len(d),size=(CFG["bootstrap_draws"],len(d)))
        for budget in CFG["budget_usd_per_1000"][cat]:
            loc = {k:interpolate(v,budget) for k,v in objects.items()}
            if any(v is None for v in loc.values()):
                continue
            rival = max(["format","question","random"],key=lambda k:loc[k].mean())
            delta = loc["text"] - loc[rival]
            low,high = np.quantile(delta[boot].mean(axis=1),[.025,.975])
            budgets.append(dict(category=cat,usd_per_1000=budget,best_simple=rival,**{m+"_accuracy":v.mean() for m,v in loc.items()},delta_text_pp=delta.mean()*100,paired_lo_pp=low*100,paired_hi_pp=high*100))
    mt = pd.DataFrame(metrics)
    prefix = "sensitivity_" if sensitivity else ""
    if not sensitivity:
        mt.to_csv(OUT/"metrics.csv",index=False)
    pd.DataFrame(budgets).to_csv(OUT/(prefix+"budget_comparison.csv"),index=False)
    pd.DataFrame(desc).to_csv(OUT/(prefix+"ceiling.csv"),index=False)
    for entry in audits:
        ds = raw[raw.cat==entry["category"]]
        entry.update(complete_rows=len(ds),unique_exact_questions=ds.q.map(norm).nunique(),retained_groups=int((rows.cat==entry["category"]).sum()))
    pd.DataFrame(audits).fillna(0).to_csv(OUT/(prefix+"audit.csv"),index=False)
    if sensitivity:
        (OUT/"sensitivity_run.json").write_text(json.dumps(dict(seconds=time.perf_counter()-start,controller_process_seconds=clocks),indent=2))
        return
    fig, axes = plt.subplots(1,2,figsize=(11,4.5))
    names={"random":"Случайный выбор","question":"Только вопрос","format":"Длина и формат","text":"Текст ответа","oracle":"Идеальный каскад"}
    for ax,(cat,frame) in zip(axes,mt.groupby("category",sort=True)):
        for m,label in names.items():
            v=frame[frame.method==m]
            ax.plot(v.usd_per_1000,v.accuracy*1000,label=label,linestyle="--" if m=="oracle" else "-")
        ax.set(title={"grade-school-math":"GSM8K · валидация","arc-challenge":"ARC · перенос"}[cat],xlabel="Исторические доллары США / 1 000 запросов",ylabel="Правильных ответов / 1 000 запросов")
        ax.grid(alpha=.25)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT/"pilot.png",dpi=150)
    import os
    import sys
    (OUT/"run.json").write_text(json.dumps(dict(cpu=platform.processor(),python=sys.version,logical_cpus=os.cpu_count(),blas_threads=1,packages=dict(numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,matplotlib=matplotlib.__version__),elapsed_seconds=time.perf_counter()-start,controller_process_seconds=clocks,source_shape=[36497,37]),indent=2),encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("routerbench",type=Path)
    parser.add_argument("gsm8k_train",type=Path)
    parser.add_argument("--sensitivity",action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.routerbench,args.gsm8k_train,args.sensitivity)
