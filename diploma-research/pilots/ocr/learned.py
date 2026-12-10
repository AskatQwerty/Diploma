"""Exploratory fitted window-value baseline. Train on fit photos; reuse the frozen validation merger."""
import argparse
import csv
import io
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
import pilot as p


def load(folder):
    sys.path.insert(0,str(folder/"vendor"))
    import lmdb
    with (p.ROOT/"by_photo"/"manifest.csv").open() as f: manifest=list(csv.DictReader(f))
    dbs={}
    for name in ["train1","train2"]:
        file=folder/(name+".mdb")
        assert p.sha(file.read_bytes())==p.C["mdb_sha256"][name]
        dbs[name]=lmdb.open(str(file),readonly=True,subdir=False,lock=False)
    train=[]; val=[]; seen=set()
    for row in sorted(manifest,key=lambda r:p.sha("value3/"+r["shard"]+"/"+r["record_id"])):
        role=row["role"]
        if role=="cal" or (role=="fit" and len(train)>=480): continue
        i=int(row["record_id"])
        with dbs[row["shard"]].begin() as t:
            word=t.get(f"label-{i:09}".encode()).decode().lower()
            if role=="fit" and word in seen: continue
            if role=="fit": seen.add(word)
            def read(k):
                b=t.get(f"{k}-{i:09}".encode())
                return np.asarray(Image.open(io.BytesIO(b)).convert("RGB").resize((128,32),Image.Resampling.BICUBIC))
            lr=read("image_lr")
            s=dict(shard=row["shard"],id=i,scene=int(row["scene_group"]),lr=lr,word=word)
            if role=="fit":
                s["hr"]=read("image_hr");train.append(s)
            else: val.append(s)
    for db in dbs.values(): db.close()
    return train,val


def candidate_features(image,read):
    out=[]
    gray=image.mean(2)/255
    grad=np.abs(np.diff(gray,axis=1,append=gray[:,-1:]))+np.abs(np.diff(gray,axis=0,append=gray[-1:,:]))
    for k,x in enumerate(p.XS):
        window=gray[:,x:x+p.WIDTH];d=grad[:,x:x+p.WIDTH]
        in_window=(read["pos"]>=x)&(read["pos"]<x+p.WIDTH)
        p0=read["conf"][in_window]
        highlights=[k==0,k==1,k==2,len(read["text"]),np.mean(read["conf"]) if read["text"] else 0.,
                    len(p0),not len(p0),p0.min() if len(p0) else 0.,p0.mean() if len(p0) else 0.,
                    window.mean(),window.std(),d.mean(),d.std(),d.mean()/(grad.mean()+.001),
                    window.std()/(gray.std()+.001)]
        out.append(highlights)
    return np.array(out,dtype=float)


def evaluate(val,selection):
    source=p.ROOT/"by_photo"
    with (source/"counterfactuals.csv").open() as f:
        counter={(r["shard"],int(r["id"]),int(r["window"])):r for r in csv.DictReader(f)}
    with (source/"choices.csv").open() as f:
        control={(r["shard"],int(r["id"]),r["fusion"]):r for r in csv.DictReader(f) if r["method"]=="confidence"}
    metrics=[]; detail=[]; ci=[]
    for fusion in ["forced","optional"]:
        diffs=defaultdict(list)
        for s,j in zip(val,selection):
            key=s["shard"],s["id"]
            best=counter[*key,int(j)]
            base=int(best["base_correct"]); accepted=fusion=="forced" or float(best["word_gain_score"])>0
            end=int(best["fused_correct"]) if accepted else base
            final_deleted=int(best["fused_deleted"] if accepted else best["base_deleted"])
            ref=control[*key,fusion]
            diff=end-int(ref["final_correct"])
            diffs[s["scene"]].append(diff)
            detail.append(dict(shard=key[0],id=key[1],scene=s["scene"],fusion=fusion,window=j,
                               base_correct=base,final_correct=end,fixed=int(end>base),spoiled=int(end<base),
                               accepted=int(accepted),base_deleted=int(best["base_deleted"]),end_deleted=final_deleted,
                               ref_chars=int(best["ref_chars"]),diff_vs_confidence=diff))
        for shard in ["all","train1","train2"]:
            use=[r for r in detail if r["fusion"]==fusion and shard in [r["shard"],"all"]]
            cols=["base_correct","final_correct","fixed","spoiled","accepted","base_deleted","end_deleted","ref_chars","diff_vs_confidence"]
            metrics.append(dict(shard=shard,fusion=fusion,n=len(use),**{k:sum(r[k] for r in use) for k in cols}))
        totals=np.array([sum(v) for v in diffs.values()]); sizes=np.array([len(v) for v in diffs.values()])
        rng=np.random.default_rng(514); idx=rng.integers(len(sizes),size=(2000,len(sizes)))
        bootstrap=100*totals[idx].sum(1)/sizes[idx].sum(1)
        ci.append(dict(fusion=fusion,photo_groups=len(sizes),n=sizes.sum(),delta=totals.sum(),
                       delta_per100=100*totals.sum()/sizes.sum(),lo95=np.quantile(bootstrap,.025),hi95=np.quantile(bootstrap,.975)))
    p.csv_out("value_metrics.csv",metrics); p.csv_out("value_choices.csv",detail); p.csv_out("value_by_photo_intervals.csv",ci)


def run(folder):
    start=time.perf_counter(); train,val=load(folder)
    opt=ort.SessionOptions(); opt.intra_op_num_threads=2;opt.inter_op_num_threads=1
    assert p.sha((folder/"rec.onnx").read_bytes())==p.C["model_sha256"]
    model=ort.InferenceSession(str(folder/"rec.onnx"),sess_options=opt,providers=["CPUExecutionProvider"])
    raw=p.recognize(model,[s["lr"] for s in train+val])
    train_raw=raw[:len(train)]
    X=np.vstack([candidate_features(s["lr"],r) for s,r in zip(train,train_raw)])
    base_correct=np.array([s["word"]==r["text"] for s,r in zip(train,train_raw)],dtype=int)
    outcomes=[]
    for x in p.XS:
        reads=p.recognize(model,[p.fuse(s["lr"],s["hr"],x) for s in train])
        end=np.array([s["word"]==r["text"] for s,r in zip(train,reads)],dtype=int)
        outcomes.append(end-base_correct)
    y=np.stack(outcomes,axis=1).ravel()
    mu,sd=X.mean(0),X.std(0); sd[sd<1e-6]=1.
    a=(X-mu)/sd
    weights=np.linalg.solve(a.T@a+12*np.eye(a.shape[1]),a.T@(y-y.mean()))
    choices=[]
    for r,s in zip(raw[len(train):],val):
        score=((candidate_features(s["lr"],r)-mu)/sd)@weights+y.mean()
        choices.append(max(p.ORDER,key=lambda k:score[k]))
    evaluate(val,choices)
    p.csv_out("value_run.csv",[dict(seconds=round(time.perf_counter()-start,1),fit_words=len(train),
                fit_photo_groups=len({s["scene"] for s in train}),fit_counterfactuals=len(y),
                fit_positive=int((y>0).sum()),fit_negative=int((y<0).sum()),fit_zero=int((y==0).sum()),
                validation_words=len(val),validation_photos=len({s["scene"] for s in val}),features=X.shape[1],ridge=12)])


if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("cache",type=Path);run(a.parse_args().cache)
