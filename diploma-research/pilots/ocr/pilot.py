"""One real HR patch per word. Run prepare.py first. Outputs contain numeric IDs and derived metrics only."""
import argparse
import csv
import hashlib
import io
import json
import platform
import re
import sys
import time
from collections import defaultdict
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

ROOT=Path(__file__).resolve().parent
C=json.loads((ROOT/"config.json").read_text())
XS=C["region_starts"]
WIDTH=C["region_width"]
ORDER=C["selection_fallback_order"]


def sha(s):
    if isinstance(s,str): s=s.encode()
    return hashlib.sha256(s).hexdigest()


def csv_out(name,rows):
    with (ROOT/name).open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_data(folder):
    sys.path.insert(0,str(folder/"vendor"))
    import lmdb
    old_rng=np.random.default_rng(C["selection_seed"])
    seen=set()
    old=[]
    all_records=[]
    filters=[]
    dbs={}
    for shard in ["train1","train2"]:
        fname=folder/(shard+".mdb")
        assert sha(fname.read_bytes())==C["mdb_sha256"][shard]
        dbs[shard]=lmdb.open(str(fname),subdir=False,readonly=True,lock=False)
        with dbs[shard].begin() as t:
            n=int(t.get(b"num-samples")); missing=bad=duplicate=0
            pools=defaultdict(list)
            for i in range(1,n+1):
                raw,low,high=(t.get(f"{k}-{i:09}".encode()) for k in ["label","image_lr","image_hr"])
                if not(raw and low and high): missing+=1; continue
                word=raw.decode().lower()
                if not re.fullmatch("[a-z0-9]{1,20}",word): bad+=1; continue
                digest=sha(low)
                if digest in seen: duplicate+=1; continue
                seen.add(digest)
                bucket=int(sha("958/"+word)[:8],16)%100
                role="fit" if bucket<65 else ("cal" if bucket<81 else "val")
                row=dict(shard=shard,id=i,word=word,role=role,lr_sha=digest)
                pools[role].append(row)
                all_records.append(row)
            for role,pool in pools.items():
                order=old_rng.permutation(len(pool))[:C["per_shard_limit"][role]]
                old.extend(pool[j] for j in order)
            filters.append(dict(shard=shard,records=n,missing=missing,excluded_label=bad,duplicate=duplicate,eligible=sum(map(len,pools.values()))))
    excluded={s["word"] for s in old}
    assert len(excluded)==1504
    items=[dict(s) for s in old if s["role"] in ["cal","fit"]]
    used=set(excluded)
    for shard,n in C["validation_target"].items():
        by_hash=sorted((s for s in all_records if s["shard"]==shard),
                       key=lambda s:sha(f"fresh79/{shard}/{s['id']}"))
        count=0
        for s in by_hash:
            word=s["word"]
            low,high=C["validation_length"]
            if word in used or not low<=len(word)<=high: continue
            items.append(dict(s,role="validation"))
            used.add(word); count+=1
            if count==n: break
    manifests=[]
    group_ids={}
    for s in items:
        with dbs[s["shard"]].begin() as t:
            for k,name in [("image_lr","lr"),("image_hr","hr")]:
                b=t.get(f"{k}-{s['id']:09}".encode())
                im=Image.open(io.BytesIO(b)).convert("RGB")
                s[name]=np.asarray(im.resize((128,32),Image.Resampling.BICUBIC))
        group=group_ids.setdefault(s["word"],len(group_ids)+1)
        manifests.append(dict(shard=s["shard"],record_id=s["id"],role=s["role"],word_group_id=group))
    for db in dbs.values(): db.close()
    csv_out("manifest.csv",manifests); csv_out("filters.csv",filters)
    return items,lmdb.__version__


def restoration_model():
    return nn.Sequential(nn.Conv2d(3,12,5,padding=2),nn.ReLU(),nn.Conv2d(12,12,3,padding=1),
                         nn.ReLU(),nn.Conv2d(12,3,3,padding=1))


def restore(fit,read,save=None):
    seed=C["restoration_seed"]
    torch.manual_seed(seed); torch.set_num_threads(2)
    net=restoration_model()
    torch.nn.init.zeros_(net[-1].weight); torch.nn.init.zeros_(net[-1].bias)
    opt=torch.optim.Adam(net.parameters(),lr=C["learning_rate"])
    def tensor(rows,key): return torch.from_numpy(np.stack([s[key] for s in rows])).permute(0,3,1,2).float()/255
    x=tensor(fit,"lr"); y=tensor(fit,"hr")
    for epoch in range(C["epochs"]):
        perm=np.random.default_rng(188+epoch).permutation(len(fit))
        for ids in np.array_split(perm,int(np.ceil(len(fit)/C["batch"]))):
            z=x[ids]
            loss=nn.functional.l1_loss(z+net(z),y[ids])
            opt.zero_grad(); loss.backward(); opt.step()
    if save is not None:
        np.savez(save,**{k:v.detach().numpy() for k,v in net.state_dict().items()})
    with torch.no_grad():
        return torch.cat([((z+net(z)).clamp(0,1)*255).round().byte().permute(0,2,3,1)
                          for z in tensor(read,"lr").split(32)]).numpy()


def recognize(session,images):
    chars=[""]+session.get_modelmeta().custom_metadata_map["character"].splitlines()+[" "]
    result=[]
    for st in range(0,len(images),12):
        a=np.stack([np.asarray(Image.fromarray(x).resize((192,48),Image.Resampling.BILINEAR))[:,:,::-1] for x in images[st:st+12]])
        a=(a.transpose(0,3,1,2).astype(np.float32)/127.5)-1
        a=np.pad(a,((0,0),(0,0),(0,0),(0,128)))
        probs=session.run(None,{session.get_inputs()[0].name:a})[0]
        for prob in probs:
            ids=prob.argmax(1); text=[]; conf=[]; pos=[]
            for t,idx in enumerate(ids):
                if not idx or (t and ids[t-1]==idx): continue
                ch=chars[idx].lower()
                if re.fullmatch("[a-z0-9]",ch):
                    text.append(ch); conf.append(float(prob[t,idx]))
                    pos.append(min(127.99,(t+.5)*(320/len(ids))*(128/192)))
            result.append(dict(text="".join(text),conf=np.array(conf),pos=np.array(pos)))
    return result


def align(a,b):
    n,m=len(a),len(b)
    d=np.zeros((n+1,m+1),int)
    d[:,0]=np.arange(n+1); d[0,:]=np.arange(m+1)
    for i in range(1,n+1):
        for j in range(1,m+1):
            d[i,j]=min(d[i-1,j-1]+(a[i-1]!=b[j-1]),d[i-1,j]+1,d[i,j-1]+1)
    i,j=n,m; cols=[]
    while i or j:
        if i and j and d[i,j]==d[i-1,j-1]+(a[i-1]!=b[j-1]):
            i-=1; j-=1; cols.append((i,j))
        elif i and d[i,j]==d[i-1,j]+1:
            i-=1; cols.append((i,None))
        else:
            j-=1; cols.append((None,j))
    return cols[::-1],d[n,m]


def fit_logit(features,labels):
    x=np.asarray(features,dtype=float); y=np.array(labels,dtype=float)
    mu=x.mean(0); sd=x.std(0); sd[sd<1e-6]=1.
    def design(z):
        return np.column_stack([np.ones(len(z)),(np.asarray(z)-mu)/sd])
    mat=design(x); w=np.zeros(mat.shape[1]); reg=np.diag([.001]+[.5]*x.shape[1])
    for _ in range(35):
        p=1/(1+np.exp(-np.clip(mat@w,-30,30)))
        step=np.linalg.solve(mat.T@(mat*(p*(1-p))[:,None])+reg,mat.T@(p-y)+reg@w)
        w-=step
        if np.max(abs(step))<1e-6: break
    def predict(z): return 1/(1+np.exp(-np.clip(design(z)@w,-30,30)))
    predict.params={"mu":mu,"sd":sd,"w":w}
    return predict


def word_features(read):
    p=read["conf"]
    return [not len(p),np.log1p(len(p)),np.mean(p) if len(p) else 0,np.min(p) if len(p) else 0,
            np.mean(np.log(p.clip(1e-6,1))) if len(p) else -10]


def fuse(lr,hr,x):
    # HR is used only inside this window; the margin crossfades into the LR neighbourhood.
    width=WIDTH
    blend=C["edge_blend_px"]
    alpha=np.ones(width)
    if x: alpha[:blend]=np.arange(1,blend+1)/(blend+1)
    if x+width<128: alpha[-blend:]=np.arange(blend,0,-1)/(blend+1)
    alpha=alpha[None,:,None]
    mixed=lr.copy()
    mixed[:,x:x+width]=np.round(lr[:,x:x+width]*(1-alpha)+hr[:,x:x+width]*alpha).astype(np.uint8)
    return mixed


def local_scores(pos,weight,minimum=False):
    scores=[]
    for x in XS:
        here=weight[(pos>=x)&(pos<x+WIDTH)]
        scores.append((max(here),np.mean(here)) if minimum and len(here) else
                      ((-1.,-1.) if minimum else (float(here.sum()),)))
    return scores


def locations(raw,rest,ref,calibrator):
    raw_p=raw["conf"]
    if len(raw_p):
        logit=np.log(raw_p.clip(1e-6,1-1e-6)/(1-raw_p.clip(1e-6,1-1e-6)))
        err=1-calibrator(logit[:,None])
    else: err=np.array([])
    base=local_scores(raw["pos"],err,True)
    cols,_=align(raw["text"],rest["text"])
    positions=[]
    for i,j in cols:
        if i is not None and j is not None and raw["text"][i]==rest["text"][j]: continue
        if i is None: positions.append(rest["pos"][j])
        elif j is None: positions.append(raw["pos"][i])
        else: positions.append((raw["pos"][i]+rest["pos"][j])/2)
    diff=local_scores(np.array(positions),np.ones(len(positions)))
    policies=dict(confidence=max(ORDER,key=lambda k:base[k]),disagreement=max(ORDER,key=lambda k:(diff[k],base[k])))
    if ref is None: return policies
    # Error-localisation oracle estimates latent positions of missing characters by interpolation.
    cols,_=align(ref,raw["text"]); anchors=[(i,raw["pos"][j]) for i,j in cols if i is not None and j is not None]
    def refpos(i):
        xp=[-.5]+[a[0] for a in anchors]+[len(ref)-.5]
        fp=[0]+[a[1] for a in anchors]+[128]
        return np.interp(i,xp,fp)
    ep=[raw["pos"][j] if j is not None else refpos(i) for i,j in cols
        if i is None or j is None or ref[i]!=raw["text"][j]]
    orc=local_scores(np.array(ep),np.ones(len(ep)))
    policies["labelled_error"]=max(ORDER,key=lambda k:(orc[k],base[k]))
    return policies


def simulate(items,folder,save_demo=False):
    fit=[s for s in items if s["role"]=="fit"]
    rows=[s for s in items if s["role"]!="fit"]
    opt=ort.SessionOptions(); opt.intra_op_num_threads=2; opt.inter_op_num_threads=1
    assert sha((folder/"rec.onnx").read_bytes())==C["model_sha256"]
    session=ort.InferenceSession(str(folder/"rec.onnx"),sess_options=opt,providers=["CPUExecutionProvider"])
    raw=recognize(session,[s["lr"] for s in rows])
    rest=recognize(session,restore(fit,rows,folder/"demo_restoration.npz" if save_demo else None))
    patches=[recognize(session,[fuse(s["lr"],s["hr"],x) for s in rows]) for x in XS]
    char_x=[]; char_y=[]; word_x=[]; word_y=[]
    for i,s in enumerate(rows):
        if s["role"]!="cal": continue
        ref=s["word"]; read=raw[i]
        cols,_=align(ref,read["text"])
        for a,b in cols:
            if b is None: continue
            p=np.clip(read["conf"][b],1e-6,1-1e-6); char_x.append([np.log(p/(1-p))])
            char_y.append(a is not None and ref[a]==read["text"][b])
        for candidate in [read]+[pr[i] for pr in patches]:
            word_x.append(word_features(candidate)); word_y.append(candidate["text"]==ref)
    cal_char=fit_logit(char_x,char_y); cal_word=fit_logit(word_x,word_y)
    if save_demo:
        for name,model in [("character",cal_char),("word",cal_word)]:
            np.savez(folder/("demo_"+name+".npz"),**model.params)
    output=[]; audit=[]
    for i,s in enumerate(rows):
        if s["role"]!="validation": continue
        ref=s["word"]
        candidates=[pr[i] for pr in patches]+[raw[i]]
        texts=[c["text"] for c in candidates]
        score=cal_word([word_features(c) for c in candidates])
        alignments=[align(ref,t) for t in texts]
        exact=np.array([t==ref for t in texts])
        omissions=np.array([sum(j is None for a,j in c) for c,d in alignments])
        dist=np.array([d for c,d in alignments])
        choices=locations(raw[i],rest[i],ref,cal_char)
        identifier=f"{s['shard']}/{s['id']}"
        choices["random"]=int(sha(str(C["random_seed"])+identifier)[:16],16)%len(XS)
        choices["outcome_oracle"]=max(ORDER,key=lambda k:(exact[k],-dist[k]))
        for j in range(3):
            audit.append(dict(shard=s["shard"],id=s["id"],window=j,x=XS[j],width=WIDTH,base_correct=int(exact[3]),
                              fused_correct=int(exact[j]),base_deleted=omissions[3],fused_deleted=omissions[j],
                              fused_dist=dist[j],word_gain_score=score[j]-score[3],ref_chars=len(ref)))
        for fusion in ["forced","optional"]:
            for method,j in choices.items():
                h=j if fusion=="forced" or score[j]>score[3] else 3
                if method=="outcome_oracle":
                    # Oracle of the same merger's candidate set; optional merger may reject patches.
                    indices=[(k if fusion=="forced" or score[k]>score[3] else 3) for k in range(3)]
                    j=max(ORDER,key=lambda k:(exact[indices[k]],-dist[indices[k]]))
                    h=indices[j]
                output.append(dict(shard=s["shard"],id=s["id"],fusion=fusion,method=method,window=j,
                    accepted=int(h!=3),base_correct=int(exact[3]),final_correct=int(exact[h]),fixed=int(exact[h] and not exact[3]),
                    spoiled=int(exact[3] and not exact[h]),base_deleted=omissions[3],end_deleted=omissions[h],ref_chars=len(ref)))
        # With truth at selection and fallback, this is an absolute ceiling for these three composites.
        h=max([3]+ORDER,key=lambda j:(exact[j],-dist[j]))
        output.append(dict(shard=s["shard"],id=s["id"],fusion="perfect_fallback",method="outcome_oracle",window=h if h<3 else 1,
                    accepted=int(h!=3),base_correct=int(exact[3]),final_correct=int(exact[h]),fixed=int(exact[h] and not exact[3]),
                    spoiled=int(exact[3] and not exact[h]),base_deleted=omissions[3],end_deleted=omissions[h],ref_chars=len(ref)))
    return output,audit


def summarize(out,audit):
    csv_out("choices.csv",out); csv_out("counterfactuals.csv",audit)
    metrics=[]; intervals=[]
    for shard in ["all","train1","train2"]:
        data=[r for r in out if shard=="all" or r["shard"]==shard]
        grouped=defaultdict(list)
        for r in data: grouped[r["fusion"],r["method"]].append(r)
        for (f,m),rs in grouped.items():
            reduced={k:sum(r[k] for r in rs) for k in ["base_correct","final_correct","fixed","spoiled","base_deleted","end_deleted","accepted","ref_chars"]}
            metrics.append(dict(shard=shard,fusion=f,method=m,n=len(rs),**reduced))
        for f in ["forced","optional"]:
            rs=grouped[f,"disagreement"]; other=grouped[f,"confidence"]
            assert [(s["shard"],s["id"]) for s in rs]==[(s["shard"],s["id"]) for s in other]
            diff=np.array([a["final_correct"]-b["final_correct"] for a,b in zip(rs,other)])
            rng=np.random.default_rng(921)
            boost=rng.choice(diff,(C["bootstrap_draws"],len(diff))).mean(1)*100
            intervals.append(dict(shard=shard,fusion=f,comparison="disagreement_minus_confidence",
                                  delta_correct=diff.sum(),delta_per100=100*diff.mean(),lo95=np.quantile(boost,.025),hi95=np.quantile(boost,.975)))
    csv_out("metrics.csv",metrics); csv_out("paired_intervals.csv",intervals)
    a=defaultdict(list)
    for r in audit: a[r["shard"],r["id"]].append(r)
    random_rows=[]
    for seed in range(C["random_repeats"]):
        rng=np.random.default_rng(5000+seed)
        for f in ["forced","optional"]:
            good=n=0
            for p in a.values():
                r=p[rng.integers(3)]
                good+=r["fused_correct"] if f=="forced" or r["word_gain_score"]>0 else r["base_correct"]
                n+=1
            random_rows.append(dict(seed=5000+seed,fusion=f,total=n,correct=good))
    csv_out("random_repeats.csv",random_rows)
    order=["random","confidence","disagreement","labelled_error","outcome_oracle"]
    names=["Случайно","Уверенность","Расхождение","Разметка ошибки","Лучший из трёх"]
    fig,ax=plt.subplots(figsize=(9,4.9))
    for delta,f,title in [(-.18,"forced","Обязательное слияние"),(.18,"optional","С выбором результата")]:
        ms={r["method"]:r for r in metrics if r["shard"]=="all" and r["fusion"]==f}
        vals=[ms[k]["fixed"]-ms[k]["spoiled"] for k in order]
        bar=ax.bar(np.arange(len(order))+delta,vals,.34,label=title)
        ax.bar_label(bar,padding=2)
    ax.axhline(0,color="black",lw=.8);ax.set_xticks(np.arange(len(order)),names)
    ax.set(ylabel="Прирост числа полностью верных строк, шт.",xlabel="Выбор одного HR-участка",
           title=f"TextZoom, {len(a)} новых слов. Изменение относительно исходного OCR")
    ax.legend(); ax.margins(y=.18);fig.tight_layout();fig.savefig(ROOT/"chart.png",dpi=140)


if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("cache",type=Path); args=p.parse_args()
    start=time.perf_counter()
    items,lmdb_version=load_data(args.cache)
    print({role:sum(r["role"]==role for r in items) for role in ["fit","cal","validation"]},flush=True)
    outputs,audit=simulate(items,args.cache,save_demo=True); summarize(outputs,audit)
    env=dict(seconds=round(time.perf_counter()-start,2),device="CPU, 2 threads",python=platform.python_version(),
             numpy=np.__version__,torch=torch.__version__,matplotlib=matplotlib.__version__,pillow=PIL.__version__,
             onnxruntime=ort.__version__,lmdb=lmdb_version,protocol_sha256=sha((ROOT/"PROTOCOL.md").read_bytes()))
    (ROOT/"run.json").write_text(json.dumps(env,indent=2))
