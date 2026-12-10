"""Repeat the patch experiment on unambiguous photo groups inferred from author annotations."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import time
import urllib.request

import numpy as np
from PIL import Image
import pilot as p

SOURCES={
    "real_sr":("1HX1hTStsIKt23HLN2F2Q74h8bbdu205a","78be5ed9778f339ee3b477be44f638ae129eda8257d2d0e82f4e4438ddad7d0a"),
    "sr_raw":("1zvxtjZ8-IGHgFKwDoE8fs3G6RlZrA3v5","23f4f67811cdcdfb34c237e96b3de9f643b9909a030f11596c1334549ed2f236")
}


def index(folder):
    lookup=defaultdict(set)
    for name,(file_id,expected) in SOURCES.items():
        path=folder/(name+".json")
        if not path.exists():
            url="https://drive.usercontent.google.com/download?id="+file_id+"&export=download&confirm=t"
            with urllib.request.urlopen(url,timeout=120) as f: data=f.read()
            if p.sha(data)!=expected: raise ValueError("Unexpected metadata hash")
            path.write_bytes(data)
        assert p.sha(path.read_bytes())==expected
        for row in json.loads(path.read_text(encoding="utf-8-sig")).values():
            tags=row.get("polygons",{}).get("wordRect",[])
            num=re.findall(r"\d+",str(row.get("rawFilename","")))
            if not num: continue
            group=f"{name}/{int(num[0])}"
            for tag in tags:
                word=str(tag.get("words",tag.get("label",""))).lower()
                lookup[word].add(group)
    return {w:next(iter(g)) for w,g in lookup.items() if len(g)==1}


def get_scene_data(folder):
    import sys,io,csv
    sys.path.insert(0,str(folder/"vendor"))
    import lmdb
    import numpy as np
    # Recreate previous word exclusions without distributing any text label.
    previous={}
    with (Path(__file__).with_name("manifest.csv")).open() as f:
        for r in csv.DictReader(f): previous[r["shard"],int(r["record_id"])]=r["role"]
    old_rng=np.random.default_rng(p.C["selection_seed"])
    mapping=index(folder)
    candidates=defaultdict(list); excluded=set(); seen=set(); all_groups=set()
    counters=defaultdict(int); dbs={}
    for shard in ["train1","train2"]:
        f=folder/(shard+".mdb");assert p.sha(f.read_bytes())==p.C["mdb_sha256"][shard]
        dbs[shard]=lmdb.open(str(f),subdir=False,readonly=True,lock=False)
        with dbs[shard].begin() as t:
            old_pools=defaultdict(list)
            for i in range(1,int(t.get(b"num-samples"))+1):
                raw,lr,hr=(t.get(f"{k}-{i:09}".encode()) for k in ["label","image_lr","image_hr"])
                if not(raw and lr and hr): continue
                w=raw.decode().lower()
                if not re.fullmatch("[a-z0-9]{1,20}",w): continue
                digest=p.sha(lr)
                if digest in seen: continue
                seen.add(digest)
                bucket=int(p.sha("958/"+w)[:8],16)%100
                old_pools["fit" if bucket<65 else ("cal" if bucket<81 else "val")].append(w)
                if previous.get((shard,i))=="validation": excluded.add(w)
                if not re.fullmatch("[a-z0-9]{3,16}",w) or w not in mapping: continue
                g=mapping[w]; all_groups.add(g); k=int(p.sha("scene71/"+g)[:8],16)%100
                split="fit" if k<55 else ("cal" if k<75 else "validation")
                candidates[split].append(dict(id=i,shard=shard,role=split,word=w,scene=g))
                counters[shard]+=1
            for role,values in old_pools.items():
                indices=old_rng.permutation(len(values))[:p.C["per_shard_limit"][role]]
                excluded.update(values[j] for j in indices)
    assert len(excluded)==2084
    selected=[]; manifest=[]; validation_words=set()
    groups={g:i+1 for i,g in enumerate(sorted(all_groups))}
    for role,cap in [("fit",1200),("cal",300),("validation",400)]:
        pool=sorted(candidates[role],key=lambda s:p.sha(f"scene_sample61/{s['shard']}/{s['id']}"))
        kept=0
        for r in pool:
            if role=="validation":
                if r["word"] in validation_words or r["word"] in excluded: continue
                validation_words.add(r["word"])
            with dbs[r["shard"]].begin() as t:
                for key,name in [("image_lr","lr"),("image_hr","hr")]:
                    b=t.get(f"{key}-{r['id']:09}".encode())
                    r[name]=np.asarray(Image.open(io.BytesIO(b)).convert("RGB").resize((128,32),Image.Resampling.BICUBIC))
            selected.append(r); kept+=1
            manifest.append(dict(shard=r["shard"],record_id=r["id"],role=role,
                                 scene_group=groups[r["scene"]],source=r["scene"].split("/")[0]))
            if kept==cap: break
    for db in dbs.values(): db.close()
    p.csv_out("manifest.csv",manifest)
    for a in candidates:
        for b in candidates:
            if a!=b:
                assert not ({q["scene"] for q in selected if q["role"]==a}&{q["scene"] for q in selected if q["role"]==b})
    print({k:sum(q["role"]==k for q in selected) for k in candidates},counters,flush=True)
    return selected


def cluster(out,items):
    info={(q["shard"],q["id"]):q["scene"] for q in items}
    table=[]
    for f in ["forced","optional"]:
        results={(r["shard"],r["id"],r["method"]):r for r in out if r["fusion"]==f}
        by_scene=defaultdict(list)
        for (shard,i,method),v in results.items():
            if method=="confidence":
                diff=results[shard,i,"disagreement"]["final_correct"]-v["final_correct"]
                by_scene[info[shard,i]].append(diff)
        totals=np.array([sum(u) for u in by_scene.values()]); n=np.array([len(u) for u in by_scene.values()])
        rng=np.random.default_rng(1723)
        idx=rng.integers(len(n),size=(p.C["bootstrap_draws"],len(n)))
        mean=100*totals[idx].sum(1)/n[idx].sum(1)
        table.append(dict(fusion=f,groups=len(n),words=n.sum(),diff=totals.sum(),diff_per100=totals.sum()*100/n.sum(),
                          lo95=np.quantile(mean,.025),hi95=np.quantile(mean,.975)))
    p.csv_out("by_photo_intervals.csv",table)


if __name__=="__main__":
    a=argparse.ArgumentParser(); a.add_argument("cache",type=Path); args=a.parse_args(); started=time.perf_counter()
    p.ROOT=p.ROOT/"by_photo"; p.ROOT.mkdir(exist_ok=True)
    records=get_scene_data(args.cache)
    out,audit=p.simulate(records,args.cache)
    p.summarize(out,audit); cluster(out,records)
    (p.ROOT/"run.json").write_text(json.dumps(dict(seconds=round(time.perf_counter()-started,1),
                                annotations_sha256={k:v[1] for k,v in SOURCES.items()}),indent=2))
