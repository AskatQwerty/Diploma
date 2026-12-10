"""Zero-update baseline when original batch IDs and verified labels are available."""
import argparse
import csv
import gzip
from pathlib import Path

import numpy as np
from pilot import C, FAULTS, save_csv


def diagnose(original, observed, trusted, assigned, speed, lo, hi):
    if np.any(original!=observed) and sorted(b.tobytes() for b in original)==sorted(b.tobytes() for b in observed):
        return "image_mixup_error"
    if np.any(trusted!=assigned):
        return "label_join_error"
    if speed<lo:
        return "small_lr"
    if speed>hi:
        return "large_lr"
    return "healthy"


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",required=True,type=Path)
    p.add_argument("--out",type=Path,default=Path(__file__).resolve().parent)
    args=p.parse_args()
    with (args.out/"episodes.csv").open(encoding="utf-8") as f: episodes=list(csv.DictReader(f))
    healthy=np.array([float(r["lr"]) for r in episodes if r["role"]=="train" and r["fault"]=="healthy"])
    low=max(float(r["lr"]) for r in episodes if r["role"]=="train" and r["fault"]=="small_lr")
    high=min(float(r["lr"]) for r in episodes if r["role"]=="train" and r["fault"]=="large_lr")
    lo=(low*healthy.min())**.5
    hi=(high*healthy.max())**.5
    x=np.frombuffer(gzip.decompress((args.data/"train-images-idx3-ubyte.gz").read_bytes())[16:],dtype=np.uint8).reshape(-1,28,28)
    y=np.frombuffer(gzip.decompress((args.data/"train-labels-idx1-ubyte.gz").read_bytes())[8:],dtype=np.uint8)
    pools=np.split(np.random.default_rng(C["data_seed"]).permutation(len(y)),[24000,32000,42000,52000])
    rows=[]
    for role,pool in zip(["iid","transfer"],pools[2:4]):
        for seed in range(*C[role+"_seeds"]):
            rng=np.random.default_rng(seed)
            normal=rng.uniform(.06,.13)
            upper=rng.uniform(.65,1.1)
            lower=rng.uniform(.002,.018)
            portion=int(rng.uniform(.78,.99)*C["batch"])
            batch=rng.choice(pool[:len(pool)*4//5],C["batch"])
            for fault in FAULTS:
                lr={"small_lr":lower,"large_lr":upper}.get(fault,normal)
                original=x[batch]
                observed=original.copy()
                trusted=y[batch]
                assigned=trusted.copy()
                if fault=="image_mixup_error": observed[:portion]=np.roll(original[:portion],1,axis=0)
                if fault=="label_join_error": assigned[:portion]=np.roll(trusted[:portion],-1)
                actual=diagnose(original,observed,trusted,assigned,lr,lo,hi)
                rows.append(dict(role=role,seed=seed,fault=fault,diagnosis=actual,
                                 correct=int(fault==actual),lower_lr_threshold=lo,upper_lr_threshold=hi))
    save_csv(args.out/"batch_audit.csv",rows)


if __name__=="__main__":
    main()
