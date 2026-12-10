"""Run only the two selected probes on a fresh checkpoint and print the diagnosis."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import pilot as p


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",required=True,type=Path)
    parser.add_argument("--episodes",type=Path,default=p.HERE/"episodes.csv")
    parser.add_argument("--seed",type=int,default=2027)
    parser.add_argument("--arch",choices=["plain","residual"],default="residual")
    parser.add_argument("--fault",choices=p.FAULTS,default="image_mixup_error")
    args=parser.parse_args()
    with args.episodes.open(encoding="utf-8") as f:
        training=[r for r in csv.DictReader(f) if r["role"]=="train"]
    models,selectors=p.train_policy(training)
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic=True
    x,y=p.read_mnist(args.data)
    rng=np.random.default_rng(args.seed)
    pool=np.random.default_rng(p.C["data_seed"]).permutation(len(y))[42000:52000]
    n=p.C["prefix_steps"]+p.C["probe_steps"]
    batches=torch.from_numpy(rng.choice(pool[:8000],(n,p.C["batch"]))).to(p.D)
    monitor=rng.choice(pool[8000:],p.C["monitor_size"],replace=False)
    mx,my=x[monitor],y[monitor]
    base_lr=rng.uniform(.06,.13)
    lr={"small_lr":.01,"large_lr":.85}.get(args.fault,base_lr)
    affected=int(rng.uniform(.78,.99)*p.C["batch"])
    state,end,row=p.checkpoint(args.arch,args.seed,args.fault,lr,affected,x,y,batches,mx,my)
    chosen=[]
    for _ in range(2):
        reg,options=selectors[tuple(chosen)]
        action=options[reg.predict(p.xmat([row],chosen))[0].argmax()]
        observed=p.probe_result(state,end,action,x,y,batches,mx,my,args.fault,lr,affected)
        row.update(observed)
        print(f"Probe: {action}; monitor CE change: {observed[action+'_monitor_ce_change']:+.5f}")
        chosen.append(action)
    key=p.pair(*chosen)
    diagnosis=p.FAULTS[models[key].predict(p.xmat([row],key))[0]]
    print(f"Diagnosis: {diagnosis}; planted condition: {args.fault}; budget: 12 SGD updates")


if __name__=="__main__":
    main()
