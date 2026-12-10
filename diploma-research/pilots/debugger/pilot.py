"""Generate matched diagnostic episodes and compare budgeted PyTorch probes on MNIST."""
import argparse
import copy
import csv
import gzip
import hashlib
import itertools
import json
import platform
import struct
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
import torch
from sklearn.ensemble import ExtraTreesClassifier, RandomForestRegressor
from sklearn.model_selection import GroupKFold
from torch import nn
from torch.nn import functional as F


HERE = Path(__file__).resolve().parent
C = json.loads((HERE / "config.json").read_text())
PROBES = C["probes"]
FAULTS = C["faults"]
D = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LOG_KEYS = ["lr", "first_train_ce", "last_train_ce", "first_train_acc", "last_train_acc",
            "monitor_start_ce","monitor_mid_ce","monitor_end_ce","monitor_start_acc","monitor_mid_acc","monitor_end_acc"]
BRANCH_KEYS = ["monitor_ce_change","monitor_acc_change","train_ce_end","train_accuracy_end"]


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(12,12,3,padding=1), nn.ReLU(), nn.Conv2d(12,12,3,padding=1))

    def forward(self, x):
        return F.relu(x + self.conv(x))


def network(arch):
    if arch == "forum":
        # Architecture reconstructed from the layer dimensions reported in topic 139899.
        model = nn.Sequential(nn.Conv2d(1,16,3),nn.ReLU(),nn.MaxPool2d(5),nn.Conv2d(16,16,3),
            nn.ReLU(),nn.Flatten(),nn.Linear(144,120),nn.ReLU(),nn.Linear(120,32),nn.ReLU(),
            nn.Linear(32,10),nn.Softmax(dim=1))
        for layer in model.modules():
            if isinstance(layer,nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
        return model.to(D)
    layers = [nn.Conv2d(1,12,3,stride=2,padding=1),nn.ReLU()]
    if arch == "residual":
        layers.append(Residual())
    layers.extend([nn.Conv2d(12,18,3,stride=2,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d((4,4)),
                   nn.Flatten(),nn.Linear(18*16,10)])
    return nn.Sequential(*layers).to(D)


def read_mnist(path):
    tensors=[]
    for fname,kind in [("train-images-idx3-ubyte.gz","images"),("train-labels-idx1-ubyte.gz","labels")]:
        content=(path/fname).read_bytes()
        assert hashlib.sha256(content).hexdigest()==C[f"train_{kind}_sha256"]
        raw=gzip.decompress(content)
        offset=16 if kind=="images" else 8
        magic,n=struct.unpack(">II",raw[:8])
        assert magic==(2051 if kind=="images" else 2049) and n==60000
        arr=np.frombuffer(raw[offset:],dtype=np.uint8).copy()
        t=torch.from_numpy(arr).to(D)
        tensors.append((t.view(n,1,28,28).float()/255-.1307)/.3081 if kind=="images" else t.long())
    return tensors


def evaluate(model, x, y):
    with torch.no_grad():
        pred=model(x)
        return torch.stack([F.cross_entropy(pred,y),(pred.argmax(1)==y).float().mean()])


def train_steps(model, x, y, batches, fault, action, lr, affected):
    optimizer=torch.optim.SGD(model.parameters(),lr=.1 if action=="reset_lr" else lr)
    log=[]
    for idx in batches:
        ix=batches[0] if action=="trusted_batch" else idx
        bx,by=x[ix],y[ix]
        if fault=="image_mixup_error" and action not in ("no_augmentation","trusted_batch"):
            bx=torch.cat([bx[:affected].roll(1,0),bx[affected:]])
        if fault=="label_join_error" and action not in ("verified_labels","trusted_batch"):
            by=torch.cat([by[:affected].roll(-1,0),by[affected:]])
        optimizer.zero_grad(set_to_none=True)
        pred=model(bx)
        loss=F.cross_entropy(pred,by)
        loss.backward()
        optimizer.step()
        log.append(torch.stack([loss.detach(),(pred.argmax(1)==by).float().mean()]))
    return torch.stack(log)


def checkpoint(arch, seed, fault, lr, affected, x, y, batches, mx, my):
    n=C["prefix_steps"]
    torch.manual_seed(seed)
    model=network(arch)
    start=evaluate(model,mx,my)
    first=train_steps(model,x,y,batches[:n//2],fault,"passive",lr,affected)
    mid=evaluate(model,mx,my)
    last=train_steps(model,x,y,batches[n//2:n],fault,"passive",lr,affected)
    end=evaluate(model,mx,my)
    logged=torch.stack([first[:4,0].mean(),last[-4:,0].mean(),first[:4,1].mean(),
        last[-4:,1].mean(),start[0],mid[0],end[0],start[1],mid[1],end[1]]).cpu().tolist()
    return model,end,dict(zip(LOG_KEYS,[lr]+logged))


def probe_result(model, end, action, x, y, batches, mx, my, fault, lr, affected):
    steps=C["probe_steps"]*(2 if action=="passive12" else 1)
    branch=copy.deepcopy(model)
    n=C["prefix_steps"]
    branch_log=train_steps(branch,x,y,batches[n:n+steps],fault,action,lr,affected)
    delta=evaluate(branch,mx,my)-end
    values=torch.cat([delta,branch_log[-2:].mean(0)]).cpu().tolist()
    return dict(zip([action+"_"+k for k in BRANCH_KEYS],values))


def simulate(data, out):
    x,y=data
    perm=np.random.default_rng(C["data_seed"]).permutation(len(y))
    roles=np.split(perm,[24000,32000,42000,52000])
    rows=[]
    usage=[]
    for role,pool in zip(["train","select","iid","transfer","forum"],roles):
        arch={"transfer":"residual","forum":"forum"}.get(role,"plain")
        train_ids,mon_ids=np.split(pool,[len(pool)*4//5])
        seen_train,seen_mon=set(),set()
        for seed in range(*C[role+"_seeds"]):
            rng=np.random.default_rng(seed)
            lr0=rng.uniform(.06,.13)
            rates={"healthy":lr0, "large_lr":rng.uniform(.65,1.1),"small_lr":rng.uniform(.002,.018)}
            if role=="forum":
                rates.update(healthy=.1,small_lr=.01)
            affected=int(rng.uniform(.78,.99)*C["batch"])
            nstep=C["prefix_steps"]
            probe=C["probe_steps"]
            batches=rng.choice(train_ids,(nstep+2*probe,C["batch"]),replace=True)
            monitor=rng.choice(mon_ids,C["monitor_size"],replace=False)
            seen_train.update(batches.ravel().tolist())
            seen_mon.update(monitor.tolist())
            batches=torch.from_numpy(batches).to(D)
            mx,my=x[monitor],y[monitor]
            for fault in (["healthy","small_lr"] if role=="forum" else FAULTS):
                lr=rates.get(fault,lr0)
                model,end,logged=checkpoint(arch,seed,fault,lr,affected,x,y,batches,mx,my)
                row=dict(role=role,arch=arch,seed=seed,fault=fault)
                row.update(logged)
                for action in [*PROBES,"passive12"]:
                    row.update(probe_result(model,end,action,x,y,batches,mx,my,fault,lr,affected))
                rows.append(row)
        usage.append(dict(role=role,available_ids=len(pool),unique_training_ids=len(seen_train),
                          unique_monitor_ids=len(seen_mon),runs=sum(r["role"]==role for r in rows)))
        print(role,len(rows),flush=True)
        save_csv(out/"episodes.csv",rows)
        save_csv(out/"data_counts.csv",usage)
    return rows


def xmat(rows, selected):
    cols=LOG_KEYS + [a+"_"+k for a in selected for k in BRANCH_KEYS]
    return np.asarray([[float(r[c]) for c in cols] for r in rows])


def fit_diagnostics(rows, subsets):
    y=[FAULTS.index(r["fault"]) for r in rows]
    models={}
    for actions in subsets:
        models[actions]=ExtraTreesClassifier(n_estimators=64,min_samples_leaf=2,max_features=1.0,
                                             random_state=C["policy_seed"],n_jobs=1).fit(xmat(rows,actions),y)
    return models


def train_policy(t):
    singles=[(a,) for a in PROBES]
    pairs=list(itertools.combinations(PROBES,2))
    subsets=[(),("passive12",),*singles,*pairs]
    models=fit_diagnostics(t,subsets)
    # Out-of-fold true-class probability is the reward for buying a result.
    reward={p:np.zeros(len(t)) for p in singles+pairs}
    for fit,hold in GroupKFold(4).split(t,groups=[r["seed"] for r in t]):
        fold_models=fit_diagnostics([t[i] for i in fit],singles+pairs)
        h=[t[i] for i in hold]
        for key,model in fold_models.items():
            reward[key][hold]=model.predict_proba(xmat(h,key))[np.arange(len(h)),truth(h)]
    selectors={}
    for selected in [(),*singles]:
        options=[a for a in PROBES if a not in selected]
        scores=np.stack([reward[(a,) if not selected else pair(selected[0],a)] for a in options],axis=1)
        scores -= scores.mean(axis=1,keepdims=True)
        reg=RandomForestRegressor(n_estimators=64,min_samples_leaf=10,max_depth=4,
            random_state=C["policy_seed"],n_jobs=1).fit(xmat(t,selected),scores)
        selectors[selected]=(reg,options)
    return models,selectors


def truth(data):
    return np.array([FAULTS.index(r["fault"]) for r in data])


def pair(a,b):
    return tuple(sorted((a,b),key=PROBES.index))


def classify(rows,out):
    t=[r for r in rows if r["role"]=="train"]
    calibration=[r for r in rows if r["role"]=="select"]
    models,selectors=train_policy(t)
    pairs=list(itertools.combinations(PROBES,2))
    fixed=max(pairs,key=lambda p: (models[p].predict(xmat(calibration,p))==truth(calibration)).sum())
    metrics,predictions,intervals=[],[],[]
    for role in ["iid","transfer","forum"]:
        data=[r for r in rows if r["role"]==role]
        y=truth(data)
        preds={}
        for name,key in [("logs",()),("logs12",("passive12",)),("fixed",fixed)]:
            pred=models[key].predict(xmat(data,key))
            preds[name]=pred
        first_model, options=selectors[()]
        first=np.asarray(options)[first_model.predict(xmat(data,())).argmax(1)]
        active=np.zeros(len(data),dtype=int)
        second=[""]*len(data)
        for a in sorted(set(first)):
            idx=np.flatnonzero(first==a)
            group=[data[i] for i in idx]
            reg,options=selectors[(a,)]
            following=np.asarray(options)[reg.predict(xmat(group,(a,))).argmax(1)]
            for b in sorted(set(following)):
                target=idx[following==b]
                for i in target: second[i]=b
                key=pair(a,b)
                active[target]=models[key].predict(xmat([data[i] for i in target],key))
        preds["active"]=active
        for name,pred in preds.items():
            metrics.append(dict(role=role,policy=name,runs=len(y),correct=int((pred==y).sum()),
                                accuracy=float((pred==y).mean()),diagnostic_steps=0 if name=="logs" else 12))
            for i,r in enumerate(data):
                actions=[first[i],second[i]] if name=="active" else (fixed if name=="fixed" else ())
                predictions.append(dict(role=role,seed=r["seed"],fault=r["fault"],policy=name,
                                        diagnosis=FAULTS[pred[i]],actions="/".join(actions)))
        groups=sorted(set(r["seed"] for r in data))
        for ref,method in [("fixed","active"),("logs12","fixed"),("logs12","active")]:
            diff=(preds[method]==y).astype(int)-(preds[ref]==y).astype(int)
            by_group=np.array([diff[[r["seed"]==s for r in data]].mean() for s in groups])
            boot=np.random.default_rng(427).choice(by_group,(4000,len(groups))).mean(axis=1)
            intervals.append(dict(role=role,method=method,reference=ref,difference_pp=100*by_group.mean(),
                lower_pp=100*np.quantile(boot,.025),upper_pp=100*np.quantile(boot,.975),seed_blocks=len(groups)))
    save_csv(out/"metrics.csv",metrics)
    save_csv(out/"diagnoses.csv",predictions)
    save_csv(out/"paired_intervals.csv",intervals)
    save_csv(out/"checklist_selection.csv",[dict(actions="/".join(p),correct=int((models[p].predict(xmat(calibration,p))
        ==truth(calibration)).sum()),n=len(calibration),selected=p==fixed) for p in pairs])
    fig,ax=plt.subplots(figsize=(8.2,4.2),layout="constrained")
    for j,(role,label) in enumerate([("iid","Та же CNN"),("transfer","Остаточная CNN")]):
        counts=[m["correct"] for m in metrics if m["role"]==role]
        bars=ax.bar(np.arange(4)+(j-.5)*.36,counts,.36,label=label,color=["#32628b","#ba733b"][j])
        ax.bar_label(bars,padding=2,fontsize=9)
    ax.set(xticks=range(4),xticklabels=["Логи","Логи + 12 шагов","Фикс. проверки","Выбор модели"],
           ylabel="Верных диагнозов из 60",xlabel="Способ диагностики",ylim=(0,70))
    ax.legend(ncols=2,loc="upper center");ax.grid(axis="y",alpha=.2)
    fig.savefig(out/"diagnoses.png",dpi=170)
    return fixed


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,default=HERE)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    start=time.monotonic()
    rows=simulate(read_mnist(args.data),args.out)
    generated=time.monotonic()
    fixed=classify(rows,args.out)
    meta=dict(torch=torch.__version__,sklearn=sklearn.__version__,numpy=np.__version__,
              python=platform.python_version(),matplotlib=matplotlib.__version__,
              device=torch.cuda.get_device_name(0) if D.type=="cuda" else "CPU",fixed=list(fixed),
              simulation_seconds=round(generated-start,2),total_seconds=round(time.monotonic()-start,2))
    (args.out/"run.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
