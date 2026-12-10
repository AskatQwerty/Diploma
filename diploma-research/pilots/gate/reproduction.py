"""Check a clean rerun against first-pilot reference values, ignoring machine-dependent latency."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
EXPECTED={
    "branches.csv":"111c815d00c1c80bc03f1e6589cacc6b11abea34c1e541b5711ab36fd6b8a52e",
    "sources.csv":"4e36c7e99e27a75b19f19ebc54f13c302d7e251859eb8e7d39466ec4fcb56289",
    "headroom.csv":"65a8bc9aca21f09bc7cd41644e525989857c7e5361430636c09ea719a68033ed",
    "lr_calibration.csv":"bbd07c6f85494e5dc3793f58a478b3f1dc9510d2281f97accf3e2a4155f86907",
}


def verify(rerun,out):
    records=[]
    for name,wanted in EXPECTED.items():
        got=hashlib.sha256((rerun/name).read_bytes()).hexdigest()
        records.append(dict(file=name,comparison="SHA256",expected=wanted,observed=got,match=int(got==wanted)))
    def values(path):
        with path.open(encoding="utf-8",newline="") as f:
            return [{k:v for k,v in r.items() if k!="ms_per_batch"} for r in csv.DictReader(f)]
    ref=values(HERE/"baseline"/"metrics.csv")
    new=values(rerun/"metrics.csv")
    records.append(dict(file="metrics.csv",comparison="all policy fields except elapsed ms",expected=len(ref),
                        observed=sum(a==b for a,b in zip(ref,new)),match=int(ref==new)))
    with (out/"baseline_reproduction.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=records[0])
        w.writeheader()
        w.writerows(records)
    (out/"baseline_reproduction_run.json").write_text((rerun/"run.json").read_text())
    return all(r["match"] for r in records)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--rerun",required=True,type=Path)
    p.add_argument("--out",type=Path,default=HERE)
    args=p.parse_args()
    if not verify(args.rerun,args.out):
        raise SystemExit("The rerun differs; see baseline_reproduction.csv.")
