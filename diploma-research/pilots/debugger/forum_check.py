"""Longer, paired reconstruction of the learning-rate change reported in forum post 139899."""
import argparse
from pathlib import Path

import numpy as np
import torch
import pilot as p


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",required=True,type=Path)
    parser.add_argument("--out",type=Path,default=p.HERE)
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic=True
    x,y=p.read_mnist(args.data)
    pool=np.random.default_rng(p.C["data_seed"]).permutation(len(y))[52000:]
    rows=[]
    for seed in range(*p.C["forum_seeds"]):
        rng=np.random.default_rng(seed)
        batches=torch.from_numpy(rng.choice(pool[:6400],(320,64))).to(p.D)
        mon=pool[6400:]
        for lr in [.01,.1]:
            torch.manual_seed(seed)
            model=p.network("forum")
            for start in range(0,320,80):
                p.train_steps(model,x,y,batches[start:start+80],"healthy","passive",lr,0)
                loss,acc=p.evaluate(model,x[mon],y[mon]).cpu().tolist()
                rows.append(dict(seed=seed,lr=lr,training_steps=start+80,monitor_images=len(mon),
                                 monitor_ce=loss,monitor_accuracy=acc))
    p.save_csv(args.out/"forum_learning_curve.csv",rows)
