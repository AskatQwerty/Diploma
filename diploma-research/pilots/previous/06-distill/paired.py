"""Paired intervals using group-stratified resampling of the same validation IDs."""
import csv
import json
from pathlib import Path
import numpy as np

base=Path(__file__).resolve().parent
c=json.loads((base/"config.json").read_text())
with (base/"predictions.csv").open() as f:
    rows=list(csv.DictReader(f))
V=c["validation_objects"]
positions=np.empty(V,int)
labels=np.arange(V)%10
for k in range(10):
    ids=np.flatnonzero(labels==k)
    positions[ids]=np.random.default_rng(900+k).permutation(len(ids))
matched=positions<(V//10)*c["validation_match_rates"][0]
sizes=[np.flatnonzero((labels==k)&(matched==m)) for k in range(10) for m in [True,False]]
rng=np.random.default_rng(993)
samples=[g[rng.integers(len(g),size=(c["bootstrap_draws"],len(g)))] for g in sizes]
out=[]
for seed in c["student_seeds"]:
    accuracy={}
    boot={}
    for method in c["methods"]:
        r=sorted((a for a in rows if a["method"]==method and int(a["seed"])==seed),key=lambda a:int(a["id"]))
        p=np.array([int(a["matched_pred"] if m else a["reverse_pred"]) for a,m in zip(r,matched)])
        ok=p==labels
        accuracy[method]=min(ok[g].mean() for g in sizes)
        boot[method]=np.min(np.stack([ok[g].mean(1) for g in samples]),axis=0)
    for comp in c["methods"]:
        if comp=="stable": continue
        delta=accuracy["stable"]-accuracy[comp]
        lo,hi=np.quantile(boot["stable"]-boot[comp],[.025,.975])
        out.append([seed,comp,delta,lo,hi])
with (base/"paired_intervals.csv").open("w",newline="") as f:
    w=csv.writer(f); w.writerow(["seed","comparator","worst_group_delta","lo95","hi95"]); w.writerows(out)
