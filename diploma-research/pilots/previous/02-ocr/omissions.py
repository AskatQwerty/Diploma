"""Exploratory word-triage analysis of the saved reads, with a fixed 10% review budget."""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
CONFIG = json.loads((BASE / "config.json").read_text())


def alignment(ref, pred):
    # Same Levenshtein tie order as pilot.py: diagonal, missing, extra.
    n, m = len(ref), len(pred)
    cost = [[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1):
        cost[i][0] = i
    for j in range(m+1):
        cost[0][j] = j
    for i in range(1,n+1):
        for j in range(1,m+1):
            cost[i][j] = min(cost[i-1][j-1]+int(ref[i-1]!=pred[j-1]),
                             cost[i-1][j]+1, cost[i][j-1]+1)
    i, j, missing = n, m, 0
    while i or j:
        if i and j and cost[i][j] == cost[i-1][j-1] + int(ref[i-1]!=pred[j-1]):
            i -= 1
            j -= 1
        elif i and cost[i][j] == cost[i-1][j]+1:
            i -= 1
            missing += 1
        else:
            j -= 1
    return missing,cost[n][m]


def features(raw, scores, restored):
    # Only the two model outputs are visible here.
    length = len(raw)
    base = [math.log1p(length), int(length == 1), int(length <= 3),
            np.mean(scores) if scores else 0., min(scores,default=0.),
            np.std(scores) if scores else 0.]
    lost, distance = alignment(raw,restored)
    return base + [int(not restored), len(restored)-length, abs(len(restored)-length),
                   lost, distance/max(1,len(restored),length)]


def fit(cal,x,y,cols):
    a=x[cal,:cols]
    mu=a.mean(0)
    sd=a.std(0)
    sd[sd < 1e-6]=1
    def design(z):
        return np.column_stack([np.ones(len(z)), (z[:,:cols]-mu)/sd])
    train=design(x[cal])
    reg=np.diag([0.0001]+[1.]*cols)
    w=np.zeros(cols+1)
    for _ in range(35):
        p=1/(1+np.exp(-np.clip(train@w,-30,30)))
        h=train.T @ (train*(p*(1-p))[:,None])+reg
        d=np.linalg.solve(h,train.T@(p-y[cal])+reg@w)
        w-=d
        if np.max(abs(d))<1e-7:
            break
    return 1/(1+np.exp(-np.clip(design(x)@w,-30,30)))


def write(name,header,rows):
    with (BASE/name).open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    with (BASE/"reads.csv").open(encoding="utf-8") as f:
        reads=list(csv.DictReader(f))
    met, detail, paired, counts = [], [], [], []
    for seed in CONFIG["seeds"]:
        r=[a for a in reads if int(a["seed"])==seed]
        ref=np.array([a["reference"] for a in r])
        assert all(ref!="")
        ids=np.array([a["id"] for a in r])
        tie=np.array([hashlib.sha256(("omission/284/"+i).encode()).hexdigest() for i in ids])
        empty=np.array([not a["bicubic"] for a in r])
        cal=np.array([a["split"]=="cal" for a in r])
        val=np.array([a["split"]=="val" for a in r])
        omissions=np.array([alignment(a["reference"],a["bicubic"])[0] for a in r])
        y=omissions>0
        features_all=np.array([features(a["bicubic"],json.loads(a["bicubic_conf"]),a["restored"]) for a in r])
        for split, mask in [("cal",cal),("val",val)]:
            added=np.array([not a["restored"] for a in r])
            lost=np.array([alignment(a["reference"],a["restored"])[0] for a in r])
            for method,e,d in [("raw",empty,omissions),("restored",added,lost)]:
                counts.append([seed,split,method,mask.sum(),(mask&e).sum(),int((d[mask]>0).sum()),d[mask].sum(),
                               d[e&mask].sum(),sum(map(len,ref[mask]))])
        for sub,mask in [("all",val),("raw_nonempty",val & ~empty)]:
            ranking={}
            n_review=mask.sum()//10
            for method,cols in [("raw",6),("raw_plus_disagreement",features_all.shape[1])]:
                risk=fit(cal & ~empty,features_all,y,cols)
                # On a word crop, empty output guarantees a deletion. Resolve ties by the same ID hash.
                risk[empty]=1.
                idx=np.flatnonzero(mask)
                ranked=idx[np.lexsort((tie[idx],-risk[idx]))]
                ranking[method]=ranked
                top=ranked[:n_review]
                tp=int(y[top].sum())
                met.append([seed,sub,method,len(idx),n_review,int(y[idx].sum()),tp,
                            tp/n_review,tp/y[idx].sum(),int(omissions[top].sum()),int(omissions[idx].sum())])
                for pos,i in enumerate(ranked):
                    detail.append([seed,sub,method,ids[i],int(empty[i]),int(omissions[i]),risk[i],pos+1,int(pos<n_review)])
            # Percentile interval for incremental recall at the same budget; resample complete words.
            groups,grp=np.unique(ref[mask],return_inverse=True)
            grp_at={idx:g for idx,g in zip(np.flatnonzero(mask),grp)}
            group_order={m:np.array([grp_at[i] for i in rr]) for m,rr in ranking.items()}
            rng=np.random.default_rng(284)
            deltas=[]
            for _ in range(CONFIG["bootstrap_draws"]):
                freq=np.bincount(rng.integers(len(groups),size=len(groups)),minlength=len(groups))
                recalls=[]
                for m,rr in ranking.items():
                    wt=freq[group_order[m]]
                    cap=wt.sum()//10
                    take=np.minimum(wt,np.maximum(0,cap-(np.cumsum(wt)-wt)))
                    recalls.append(y[rr]@take / (y[rr]@wt))
                deltas.append(recalls[1]-recalls[0])
            delta=met[-1][8]-met[-2][8]
            paired.append([seed,sub,len(groups),delta,*np.quantile(deltas,[.025,.975])])
    write("omissions_metrics.csv",["seed","subset","method","validation_crops","sent_to_review","positive_crops","detected",
                                   "precision","recall","missing_chars_in_reviewed_words","missing_chars_total"],met)
    write("omissions_counts.csv",["seed","split","read","crops","empty_reads","positive_crops","missing_chars",
                                  "missing_chars_on_empty_reads","reference_chars"],counts)
    write("omissions_intervals.csv",["seed","subset","unique_reference_words","incremental_recall","lo95","hi95"],paired)
    write("omissions_ranked.csv",["seed","subset","method","crop","empty_raw","missing_chars","risk","rank","sent_to_review"],detail)


if __name__=="__main__":
    main()
