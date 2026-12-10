"""Paired online-policy evaluation on original CIFAR-10 train images reserved by the first pilot."""
import argparse
import copy
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"baseline"))
import pilot as old

C=json.loads((HERE/"config.json").read_text())
SIMPLE=("periodic","random","confidence","wait3","ema3","dark")
SCORERS=("confidence","wait3","ema3","dark","mlp","gru")


def csvout(folder,name,rows):
    with (folder/name).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def norm_mode(source,mode):
    net=copy.deepcopy(source)
    for layer in net.modules():
        if isinstance(layer,nn.BatchNorm2d) and mode=="batch_bn":
            layer.track_running_stats=False
            layer.running_mean=None
            layer.running_var=None
            layer.train()
    return net


def make_streams(x,y,ids,count,start):
    size=C["batches"]*C["images_per_batch"]
    streams=[]
    for j in range(count):
        sid=start+j
        rng=np.random.default_rng(C["sequence_seed"]+sid)
        flags=[]
        while len(flags)<C["batches"]:
            flags += [0]*int(rng.integers(C["clean_length"][0],C["clean_length"][1]+1))
            flags += [1]*(1 if rng.random()<.5 else int(rng.integers(C["long_length"][0],C["long_length"][1]+1)))
        flags=np.array(flags[:C["batches"]],bool)
        keys=ids[j*size:(j+1)*size].reshape(C["batches"],C["images_per_batch"])
        batch=old.normalize(x[keys])
        kind="blur" if j%2==0 else "dark"
        shifted=batch[flags]
        if kind=="dark":
            batch[flags]=(shifted+1)*C["dark_factor"]-1
        else:
            k=C["blur_kernel"]
            batch[flags]=F.avg_pool2d(F.pad(shifted.flatten(0,1),(k//2,)*4,mode="reflect"),k,stride=1).reshape_as(shifted)
        streams.append(dict(id=sid,kind=kind,flags=flags,images=batch,labels=y[keys],keys=keys))
    return streams


def inputs(root):
    x,y,order,hashes=old.source_files(root)
    pos=np.cumsum([0,C["cnn_originals"],C["old_controller_originals"],C["old_val_originals"],C["old_calibration_originals"]])
    assert pos[-1]==48160 and len(order)==50000
    rng=np.random.default_rng(C["new_split_seed"])
    train_ids,cal_ids,new_ids=[rng.permutation(v) for v in (order[pos[1]:pos[2]],order[pos[3]:pos[4]],order[pos[4]:])]
    training=make_streams(x,y,train_ids,C["gate_streams"],0)
    calibration=make_streams(x,y,cal_ids,C["calibration_streams"],100)
    val=make_streams(x,y,new_ids,C["validation_streams"],200)
    held=np.concatenate([s["keys"].flatten() for s in val])
    assert len(set(held))==1792 and not (set(held)&set(order[:pos[-1]]))
    return x,y,order[:pos[1]],training,calibration,val,hashes


def observe(z,batch):
    entropy,feat=old.observable(z)
    features=np.append(feat,[batch.mean().item(),batch.std().item()]).astype(np.float32)
    return entropy,features


@torch.no_grad()
def future_loss(net,x,y):
    # BatchNorm must only see a single arriving batch; concatenation would leak the future distribution.
    logits=torch.stack([net(batch) for batch in x])
    return F.cross_entropy(logits.flatten(0,1),y.flatten()).item()


def branch(source,s,lr):
    net=copy.deepcopy(source)
    params=[p for p in net.parameters() if p.requires_grad]
    out=[]
    history=[]
    for t in range(C["batches"]-C["horizon"]):
        x=s["images"][t+1:t+1+C["horizon"]]
        y=s["labels"][t+1:t+1+C["horizon"]]
        skip=future_loss(net,x,y)
        entropy,feat=observe(net(s["images"][t]),s["images"][t])
        history.append(feat)
        before=[p.detach().clone() for p in params]
        old.update(net,entropy,lr)
        step=future_loss(net,x,y)
        out.append((old.window(history),skip-step,t,skip,step))
        if (t+1)%C["period"]:
            with torch.no_grad():
                for p,saved in zip(params,before):
                    p.copy_(saved)
    return out


class Gate(nn.Module):
    def __init__(self,history):
        super().__init__()
        self.history=history
        self.encoder=nn.GRU(6,12,batch_first=True) if history else nn.Linear(6,12)
        self.out=nn.Linear(12,1)

    def forward(self,x):
        vector=self.encoder(x)[0][:,-1] if self.history else F.relu(self.encoder(x[:,-1]))
        return self.out(vector).squeeze(-1)


def train_gates(rows,seed):
    features=torch.from_numpy(np.stack([r[0] for r in rows]))
    mu=features[:,-1].mean(0)
    sd=features[:,-1].std(0).clamp_min(1e-5)
    features=(features-mu)/sd
    target=torch.tensor([r[1] for r in rows],dtype=torch.float32)
    target=(target-target.mean())/target.std().clamp_min(1e-5)
    gates={}
    for method in ("mlp","gru"):
        torch.manual_seed(seed+1)
        model=Gate(method=="gru")
        opt=torch.optim.Adam(model.parameters(),lr=C["controller_lr"])
        for _ in range(C["controller_epochs"]):
            opt.zero_grad(set_to_none=True)
            F.mse_loss(model(features),target).backward()
            opt.step()
        gates[method]=model.eval()
    return gates,mu,sd


def score(name,h,gates,mu,sd):
    return -h[-1,4] if name=="dark" else old.priority(name,h,gates,mu,sd)


def decide(method,t,used,priority,threshold,random):
    period=C["period"]
    slot=t%period
    if method in ("never","always"):
        return method=="always"
    if method=="periodic":
        return slot==period-1
    if method=="random":
        return slot==random[t//period]
    return not used and (priority>=threshold or slot==period-1)


def policy(start,s,method,lr,fit=None,cuts=None,trace=None):
    net=copy.deepcopy(start)
    random=np.random.default_rng(s["id"]+9022).integers(C["period"],size=C["batches"]//C["period"])
    correct=0
    steps=0
    recovered=0
    recovery_images=0
    used=False
    history=[]
    if old.DEV.type=="cuda":
        torch.cuda.synchronize()
    begin=time.perf_counter()
    for t,(x,y) in enumerate(zip(s["images"],s["labels"])):
        z=net(x)
        prediction=z.argmax(1)
        good=int((prediction==y).sum())
        correct+=good
        if t and s["flags"][t-1] and not s["flags"][t]:
            recovered+=good
            recovery_images+=len(y)
        entropy,features=observe(z,x)
        history.append(features)
        if t%C["period"]==0:
            used=False
        p=score(method,old.window(history),*fit) if method in SCORERS else 0.
        action=decide(method,t,used,p,cuts[method] if method in SCORERS else 0,random)
        if action:
            old.update(net,entropy,lr)
            steps+=1
            used=True
        if trace is not None:
            row=dict(stream=s["id"],batch=t,method=method,shift=int(s["flags"][t]),mean_confidence=float(features[2]),
                     priority=float(p),step=int(action),correct=good,images=len(y),first_prediction=int(prediction[0]),
                     first_true_label=int(y[0]),first_source_batch=int(1+s["keys"][t,0]//10000),first_source_row=int(s["keys"][t,0]%10000))
            trace.append(row)
    if old.DEV.type=="cuda":
        torch.cuda.synchronize()
    return dict(correct=correct,images=s["labels"].numel(),steps=steps,recovery_correct=recovered,recovery_images=recovery_images,
                elapsed_seconds=time.perf_counter()-begin)


def calibrate(net,calibration,seed,mode):
    rows=[]
    for lr in C["rates"]:
        correct=sum(policy(net,s,"periodic",lr)["correct"] for s in calibration)
        rows.append(dict(seed=seed,mode=mode,lr=lr,correct=correct,images=len(calibration)*C["batches"]*C["images_per_batch"]))
    return max(rows,key=lambda r:r["correct"])["lr"],rows


def run(root,out,checkpoints):
    start=time.perf_counter()
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic=True
    out.mkdir(parents=True,exist_ok=True)
    checkpoints.mkdir(parents=True,exist_ok=True)
    x,y,train,gate_streams,cal,val,hashes=inputs(root)
    ids=[]
    for name,streams in (("gate_train",gate_streams),("calibration",cal),("fresh_validation",val)):
        for s in streams:
            for t,keys in enumerate(s["keys"]):
                for row in keys:
                    ids.append(dict(split=name,stream=s["id"],candidate_shift=s["kind"],batch=t,shifted=int(s["flags"][t]),
                                    official_batch=1+row//10000,official_row=row%10000))
    csvout(out,"stream_sources.csv",ids)
    metrics,branches,lrrows,competitors,trace=[],[],[],[],[]
    for seed in C["seeds"]:
        base=old.train_classifier(x,y,train,seed)
        for mode in (C["primary"],C["secondary"]):
            net=norm_mode(base,mode)
            lr,rate=calibrate(net,cal,seed,mode)
            lrrows.extend(rate)
            rows=[r for s in gate_streams for r in branch(net,s,lr)]
            fit=train_gates(rows,seed)
            cuts={m:float(np.quantile([score(m,r[0],*fit) for r in rows],.75)) for m in SCORERS}
            count={m:sum(policy(net,s,m,lr,fit,cuts)["correct"] for s in cal) for m in SIMPLE}
            best=max(count,key=count.get)
            for m,right in count.items():
                competitors.append(dict(seed=seed,mode=mode,method=m,correct=right,images=len(cal)*224,selected=int(m==best)))
            for s in val:
                header=dict(seed=seed,mode=mode,lr=lr,stream=s["id"],corruption=s["kind"])
                for _,gain,t,skip,step in branch(net,s,lr):
                    branches.append(dict(**header,batch=t,shifted=int(s["flags"][t]),ce_skip=skip,ce_step=step,gain_ce=gain))
                for method in (*SIMPLE,"never","always","mlp","gru"):
                    details=[] if seed==C["seeds"][0] and mode==C["primary"] and method=="gru" and s["id"]==201 else None
                    result=policy(net,s,method,lr,fit,cuts,details)
                    if details:
                        trace.extend(details)
                    metrics.append(dict(**header,method=method,simple_policy=best,**result))
            if seed==C["seeds"][0] and mode==C["primary"]:
                # Only saved under caller's chosen scratch folder; no model weights accompany the PR.
                torch.save(dict(cnn={k:v.cpu() for k,v in base.state_dict().items()},gru=fit[0]["gru"].state_dict(),
                                mean=fit[1],sd=fit[2],threshold=cuts["gru"],lr=lr),checkpoints/"gate-demo.pt")
            for name,records in (("metrics.csv",metrics),("branches.csv",branches),("lr_calibration.csv",lrrows),
                                ("simple_calibration.csv",competitors),("demo_trace.csv",trace)):
                csvout(out,name,records)
            print(seed,mode,"lr",lr,"simple",best,"elapsed",round(time.perf_counter()-start,1),flush=True)
    (out/"run.json").write_text(json.dumps(dict(seconds=time.perf_counter()-start,torch=torch.__version__,
        numpy=np.__version__,matplotlib=matplotlib.__version__,python=sys.version,device=str(old.DEV),
        hardware=torch.cuda.get_device_name(0) if old.DEV.type=="cuda" else "cpu",source_sha256=hashes,
        protocol_sha256=hashlib.sha256((HERE/"protocol.md").read_bytes()).hexdigest()),indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--out",type=Path,default=HERE)
    parser.add_argument("--checkpoints",type=Path,required=True)
    args=parser.parse_args()
    run(args.data,args.out,args.checkpoints)
