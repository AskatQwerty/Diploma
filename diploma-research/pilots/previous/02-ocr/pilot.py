"""Fit an image-restoration CNN and compare three selective OCR rankings on held-out crops."""
import argparse
import csv
import hashlib
import io
import json
import platform
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import PIL
from PIL import Image
import torch
from torch import nn

OUT=Path(__file__).resolve().parent
C=json.loads((OUT/"config.json").read_text())


def write(name,header,rows):
    with (OUT/name).open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(header); w.writerows(rows)


def get_images(folder):
    sys.path.insert(0,str(folder/"vendor"))
    import lmdb
    rng=np.random.default_rng(C["selection_seed"])
    samples=[]; seen=set(); counts=[]; schema={}
    for shard in ("train1","train2"):
        db=lmdb.open(str(folder/(shard+".mdb")),subdir=False,readonly=True,lock=False)
        with db.begin() as t:
            n=int(t.get(b"num-samples"))
            counts1=Counter()
            schema[shard]=sorted({k.split(b"-")[0].decode() for k,_ in t.cursor()})
            pool=defaultdict(list)
            for idx in range(1,n+1):
                def get(key): return t.get(f"{key}-{idx:09d}".encode())
                raw,low,high=get("label"),get("image_lr"),get("image_hr")
                if not(raw and low and high):
                    counts1["missing"]+=1; continue
                label=raw.decode("utf8").lower()
                if not re.fullmatch("[a-z0-9]{1,20}",label):
                    counts1["out_of_alphabet_or_length"]+=1; continue
                digest=hashlib.sha256(low).hexdigest()
                if digest in seen:
                    counts1["duplicate_lr_bytes"]+=1; continue
                seen.add(digest)
                bucket=int(hashlib.sha256(("958/"+label).encode()).hexdigest()[:8],16)%100
                split="fit" if bucket<65 else ("cal" if bucket<81 else "val")
                pool[split].append((idx,digest,label))
            for split,pop in pool.items():
                counts1["eligible_"+split]=len(pop)
                order=rng.permutation(len(pop))[:C["per_shard_limit"][split]]
                for j in order:
                    idx,digest,label=pop[j]
                    def read(key):
                        b=t.get(f"{key}-{idx:09d}".encode())
                        return np.asarray(Image.open(io.BytesIO(b)).convert("RGB").resize((128,32),Image.Resampling.BICUBIC))
                    samples.append(dict(id=f"{shard}/{idx}",label=label,shard=shard,split=split,
                                digest=digest,low=read("image_lr"),high=read("image_hr")))
            counts.append([shard,n,counts1["missing"],counts1["out_of_alphabet_or_length"],counts1["duplicate_lr_bytes"],
                           *[counts1["eligible_"+k] for k in ["fit","cal","val"]]])
        db.close()
    write("filters.csv",["shard","rows","missing","excluded_label","duplicate_lr","eligible_fit","eligible_cal","eligible_val"],counts)
    write("manifest.csv",["id","split","label","lr_sha256"],[[s["id"],s["split"],s["label"],s["digest"]] for s in samples])
    return samples,schema,lmdb.__version__


def align(ref,pred):
    """Return columns (reference index, prediction index); prefer diagonal in ties."""
    d=np.zeros((len(ref)+1,len(pred)+1),int)
    d[:,0]=np.arange(len(ref)+1); d[0]=np.arange(len(pred)+1)
    for i,a in enumerate(ref,1):
        for j,b in enumerate(pred,1):
            d[i,j]=min(d[i-1,j-1]+(a!=b),d[i-1,j]+1,d[i,j-1]+1)
    i,j=len(ref),len(pred); cols=[]
    while i or j:
        if i and j and d[i,j]==d[i-1,j-1]+(ref[i-1]!=pred[j-1]):
            i-=1; j-=1; cols.append((i,j))
        elif i and d[i,j]==d[i-1,j]+1:
            i-=1; cols.append((i,None))
        else:
            j-=1; cols.append((None,j))
    return cols[::-1]


def restoration(fit,all_read,seed):
    torch.manual_seed(seed)
    device="cuda" if torch.cuda.is_available() else "cpu"
    net=nn.Sequential(nn.Conv2d(3,12,5,padding=2),nn.ReLU(),nn.Conv2d(12,12,3,padding=1),
                      nn.ReLU(),nn.Conv2d(12,3,3,padding=1)).to(device)
    torch.nn.init.zeros_(net[-1].weight); torch.nn.init.zeros_(net[-1].bias)
    opt=torch.optim.Adam(net.parameters(),lr=C["learning_rate"])
    def tensor(samples,k): return torch.from_numpy(np.stack([s[k] for s in samples])).permute(0,3,1,2).to(device).float()/255
    x=tensor(fit,"low"); y=tensor(fit,"high")
    for epoch in range(C["epochs"]):
        for ids in np.array_split(np.random.default_rng(188+epoch).permutation(len(fit)),int(np.ceil(len(fit)/C["batch"]))):
            src=x[ids]
            loss=nn.functional.l1_loss(src+net(src),y[ids])
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return torch.cat([((z+net(z)).clamp(0,1)*255).round().byte().permute(0,2,3,1).cpu()
                          for z in tensor(all_read,"low").split(32)]).numpy()


def ocr(session,images):
    chars=[""]+session.get_modelmeta().custom_metadata_map["character"].splitlines()+[" "]
    result=[]
    for start in range(0,len(images),12):
        block=images[start:start+12]
        a=np.stack([np.asarray(Image.fromarray(x).resize((192,48),Image.Resampling.BILINEAR))[:,:,::-1] for x in block])
        a=(a.transpose(0,3,1,2).astype(np.float32)/127.5)-1.
        a=np.pad(a,((0,0),(0,0),(0,0),(0,128)))
        out=session.run(None,{session.get_inputs()[0].name:a})[0]
        assert out.shape[2]==len(chars)
        for prob in out:
            ids=prob.argmax(1); text=[]; conf=[]
            for t,idx in enumerate(ids):
                if idx==0 or (t>0 and idx==ids[t-1]): continue
                char=chars[idx].lower()
                if re.fullmatch("[a-z0-9]",char):
                    text.append(char); conf.append(float(prob[t,idx]))
            result.append(("".join(text),conf))
    return result


def encode(sample,preds,scored):
    """Calibrator can use only probabilities and agreement of the two reads."""
    word,p=preds[scored]; other,q=preds[1-scored]
    peer={j:i for i,j in align(other,word) if j is not None}
    truth={j:i for i,j in align(sample["label"],word) if j is not None}
    rows=[]
    for j,ch in enumerate(word):
        i=peer[j]; ref=truth[j]
        p0=np.clip(p[j],1e-6,1-1e-6)
        rows.append([1,np.log(p0/(1-p0)),float(i is not None and other[i]==ch),
                     q[i] if i is not None else 0, float(i is None),abs(len(word)-len(other)),
                     int(ref is None or sample["label"][ref]!=ch)])
    return rows


def fit_scores(cal,val,cols):
    a=cal[:,cols]; y=cal[:,-1]; b=val[:,cols]
    reg=np.eye(len(cols))*.5; reg[0,0]=.0001
    w=np.zeros(len(cols))
    for _ in range(30):
        prob=1/(1+np.exp(-np.clip(a@w,-30,30)))
        d=np.linalg.solve(a.T@(a*(prob*(1-prob))[:,None])+reg,a.T@(prob-y)+reg@w)
        w-=d
        if np.max(np.abs(d))<1e-7: break
    return b@w


def edits(y,text):
    cols=align(y,text)
    states={i:("D" if j is None else ("M" if y[i]==text[j] else "S")) for i,j in cols if i is not None}
    return states,sum(i is None for i,j in cols)


def evaluate(items,raw,rest,seed,all_metrics,changes,predrows,intervals):
    enc={}; edit_rows=[]
    for s,low,high in zip(items,raw,rest):
        for k in [0,1]: enc[s["id"],k]=encode(s,(low,high),k)
        predrows.append([seed,s["id"],s["split"],s["label"],low[0],high[0],
                         json.dumps(low[1]),json.dumps(high[1])])
        if s["split"]!="val": continue
        a,ai=edits(s["label"],low[0]); b,bi=edits(s["label"],high[0])
        edit_rows.append([s["shard"],len(a),sum(a[i]!="M" and b[i]=="M" for i in a),
                          sum(a[i]=="M" and b[i]!="M" for i in a),ai,bi,
                          sum(t=="D" for t in a.values()),sum(t=="D" for t in b.values()),
                          int(low[0]==s["label"]),int(high[0]==s["label"]),int(len(low[0])!=len(a)),
                          int(len(high[0])!=len(a)),sum(t=="S" for t in a.values()),sum(t=="S" for t in b.values())])
    cal=[s for s in items if s["split"]=="cal"]
    for shard in ["all","train1","train2"]:
        val=[s for s in items if s["split"]=="val" and shard in ["all",s["shard"]]]
        part=[r[1:] for r in edit_rows if shard in ["all",r[0]]]
        changes.append([seed,shard,len(part),*np.sum(part,axis=0)])
        ranked={}; at90={}
        for method,k,cols in [("bicubic",0,[0,1]),("restored",1,[0,1]),("agreement",1,list(range(6)))]:
            toarray=lambda records: np.array([r for s in records for r in enc[s["id"],k]])
            ca=toarray(cal); va=toarray(val)
            scores=fit_scores(ca,va,cols)
            labels=np.array([s["label"] for s in val for _ in enc[s["id"],k]])
            # Stable sort of a reproducible randomly permuted list handles confidence ties.
            perm=np.random.default_rng(41).permutation(len(scores))
            order=perm[np.argsort(scores[perm],kind="stable")]
            errors=va[:,-1][order]; words=labels[order]
            ranked[method]=(errors,words)
            for cov in C["coverage"]:
                take=int(np.ceil(cov*len(errors)))
                risk=errors[:take].mean()
                all_metrics.append([seed,shard,method,cov,take,len(errors),int(errors[:take].sum()),risk])
                if cov==.9: at90[method]=risk
        # Cluster resampling uses complete normalized words, including all their crops.
        unique=np.unique([s["label"] for s in val])
        inv={k:np.searchsorted(unique,w) for k,(e,w) in ranked.items()}
        rng=np.random.default_rng(1500); diffs=defaultdict(list)
        for _ in range(C["bootstrap_draws"]):
            weights=np.bincount(rng.integers(len(unique),size=len(unique)),minlength=len(unique))
            risks={}
            for k,(err,w) in ranked.items():
                wt=weights[inv[k]]; target=int(np.ceil(.9*wt.sum()))
                acc=np.cumsum(wt); stop=np.searchsorted(acc,target)
                num=err[:stop]@wt[:stop]+err[stop]*(target-(acc[stop-1] if stop else 0))
                risks[k]=num/target
            for k in ["bicubic","restored"]: diffs[k].append(risks["agreement"]-risks[k])
        for k in ["bicubic","restored"]:
            intervals.append([seed,shard,k,len(unique),at90["agreement"]-at90[k],*np.quantile(diffs[k],[.025,.975])])


def main(folder):
    t=time.perf_counter()
    torch.set_num_threads(2)
    samples,schema,lmdb_ver=get_images(folder)
    fit=[s for s in samples if s["split"]=="fit"]
    exam=[s for s in samples if s["split"]!="fit"]
    options=ort.SessionOptions(); options.intra_op_num_threads=2; options.inter_op_num_threads=1
    session=ort.InferenceSession(str(folder/"rec.onnx"),sess_options=options,providers=["CPUExecutionProvider"])
    assert hashlib.sha256((folder/"rec.onnx").read_bytes()).hexdigest()==C["model_sha256"]
    raw=ocr(session,[s["low"] for s in exam])
    met=[]; ed=[]; pred=[]; intervals=[]
    for seed in C["seeds"]:
        restored=ocr(session,restoration(fit,exam,seed))
        evaluate(exam,raw,restored,seed,met,ed,pred,intervals)
        print(seed,"completed",flush=True)
    write("metrics.csv",["seed","shard","method","target_coverage","accepted","emitted","wrong_accepted","risk"],met)
    write("edits.csv",["seed","shard","words","ref_chars","fixed_ref_positions","new_wrong_ref_positions",
                       "insert_raw","insert_restored","delete_raw","delete_restored","exact_raw","exact_restored",
                       "length_wrong_raw","length_wrong_restored","sub_raw","sub_restored"],ed)
    write("reads.csv",["seed","id","split","reference","bicubic","restored","bicubic_conf","restored_conf"],pred)
    write("paired_intervals.csv",["seed","shard","comparator","unique_validation_words","risk_delta","lo95","hi95"],intervals)
    fig,ax=plt.subplots(figsize=(7,4.4))
    for method,label in [("bicubic","Исходное чтение"),("restored","После восстановления"),("agreement","Согласие двух чтений")]:
        risks=np.array([[r[-1] for r in met if r[1:4]==[shard,method,cov]] for cov in C["coverage"] for shard in ["all"]])
        ax.errorbar(np.array(C["coverage"])*100,risks.mean(1)*100,yerr=risks.std(1)*100,marker="o",label=label,capsize=2)
    ax.set(xlabel="Доля принятых выданных символов, %",ylabel="Ошибка среди принятых символов, %",
           title="Валидация TextZoom, среднее ± SD по трём инициализациям")
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(OUT/"chart.png",dpi=160)
    meta=dict(seconds=round(time.perf_counter()-t,1),python=platform.python_version(),torch=torch.__version__,
              numpy=np.__version__,pillow=PIL.__version__,matplotlib=matplotlib.__version__,lmdb=lmdb_ver,onnxruntime=ort.__version__,
              device="CPU (2 threads)" if not torch.cuda.is_available() else torch.cuda.get_device_name(),
              schema=schema,sha256={f:hashlib.sha256((folder/f).read_bytes()).hexdigest() for f in ["train1.mdb","train2.mdb","rec.onnx"]})
    (OUT/"run.json").write_text(json.dumps(meta,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("data",type=Path); main(p.parse_args().data)
