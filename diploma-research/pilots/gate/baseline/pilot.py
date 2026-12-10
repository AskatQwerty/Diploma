"""Run the decision pilot from official CIFAR-10 Python training batch files."""
import argparse
import copy
import csv
import hashlib
import io
import json
import os
import pickle
import platform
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

D = Path(__file__).resolve().parent
C = json.loads((D / "config.json").read_text())
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MD5 = ["c99cafc152244af753f735de768cd75f","d4bba439e000b95fd0a9bffe97cbabec",
       "54ebc095f3ab1f0389bbae665268c751","634d18415352ddfa80567beed471001a","482c414d41f54cd18b22e5b47cb7c3cb"]


def write_csv(name,rows):
    with (D/name).open("w",encoding="utf-8",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


class DatasetReader(pickle.Unpickler):
    def find_class(self,module,name):
        allowed={("numpy","dtype"):np.dtype,("numpy","ndarray"):np.ndarray,
                 ("numpy.core.multiarray","_reconstruct"):np._core.multiarray._reconstruct}
        return allowed[(module,name)]


def source_files(root):
    images, labels, hashes = [],[],{}
    for i,md5 in enumerate(MD5,1):
        name=f"data_batch_{i}"
        blob=(root/name).read_bytes()
        assert hashlib.md5(blob).hexdigest()==md5
        hashes[name]=hashlib.sha256(blob).hexdigest()
        entry=DatasetReader(io.BytesIO(blob),encoding="bytes").load()
        assert entry[b"data"].shape==(10000,3072) and len(entry[b"labels"])==10000
        assert len(entry[b"filenames"])==10000 and all(entry[b"filenames"])
        images.append(entry[b"data"])
        labels.extend(entry[b"labels"])
    assert set(labels)==set(range(10))
    pixels=np.vstack(images)
    _,keep=np.unique([hashlib.sha256(p).hexdigest() for p in pixels],return_index=True)
    order=np.random.default_rng(C["split_seed"]).permutation(keep)
    return torch.from_numpy(pixels.reshape(-1,3,32,32)).to(DEV),torch.tensor(labels,device=DEV),order,hashes


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        stack=[]
        for a,b in [(3,16),(16,32),(32,48)]:
            stack.extend([nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(),nn.MaxPool2d(2)])
        self.net=nn.Sequential(*stack,nn.Flatten(),nn.Linear(48*4*4,10))

    def forward(self,x):
        return self.net(x)


def normalize(x):
    return x.float()/127.5-1


def train_classifier(x,y,order,seed):
    torch.manual_seed(seed)
    net=CNN().to(DEV)
    opt=torch.optim.Adam(net.parameters(),lr=C["cnn_lr"])
    rng=np.random.default_rng(C["batch_seed"])
    for _ in range(C["epochs"]):
        shuffled=rng.permutation(order)
        for i in range(0,len(shuffled),C["train_batch"]):
            ids=shuffled[i:i+C["train_batch"]]
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(net(normalize(x[ids])),y[ids]).backward()
            opt.step()
    net.eval().requires_grad_(False)
    for layer in net.modules():
        if isinstance(layer,nn.BatchNorm2d):
            layer.weight.requires_grad_(True)
            layer.bias.requires_grad_(True)
    return net


def stream_data(x,y,ids,index):
    rng=np.random.default_rng(C["stream_seed"]+index)
    flags=[]
    while len(flags)<C["batches_per_stream"]:
        flags.extend([False]*rng.integers(2,6))
        length=1 if rng.random()<0.5 else int(rng.integers(6,12))
        flags.extend([True]*length)
    flags=np.array(flags[:C["batches_per_stream"]])
    ids=ids.reshape(C["batches_per_stream"],C["batch"])
    out=normalize(x[ids])
    selected=out[flags].flatten(0,1)
    k=C["blur_kernel"]
    out[flags]=F.avg_pool2d(F.pad(selected,(k//2,)*4,mode="reflect"),k,stride=1).reshape_as(out[flags])
    return out,y[ids],flags


def update(net,entropy,adapt_lr):
    params=[p for p in net.parameters() if p.requires_grad]
    gradients=torch.autograd.grad(entropy,params)
    with torch.no_grad():
        for param,gradient in zip(params,gradients):
            param.add_(gradient,alpha=-adapt_lr)


def observable(logits):
    logp=logits.log_softmax(1)
    p=logp.exp()
    ent=-(p*logp).sum(1)
    top2=p.topk(2,dim=1).values
    feat=torch.stack([ent.mean(),ent.std(),top2[:,0].mean(),(top2[:,0]-top2[:,1]).mean()])
    return ent.mean(),feat.detach().cpu().numpy()


def window(history):
    last=history[-C["history"]:]
    return np.stack([last[0]]*(C["history"]-len(last))+last)


def branch_stream(base,stream,adapt_lr):
    x,y,flags=stream
    state=copy.deepcopy(base)
    rows=[]
    history=[]
    nfuture=C["future_batches"]
    for t in range(len(x)-nfuture):
        future_x=x[t+1:t+1+nfuture].flatten(0,1)
        future_y=y[t+1:t+1+nfuture].flatten()
        with torch.no_grad():
            ce_skip=F.cross_entropy(state(future_x),future_y).item()
        step=copy.deepcopy(state)
        entropy,feat=observable(step(x[t]))
        history.append(feat)
        update(step,entropy,adapt_lr)
        with torch.no_grad():
            ce_step=F.cross_entropy(step(future_x),future_y).item()
        rows.append((window(history),ce_skip-ce_step,t,int(flags[t]),ce_skip,ce_step))
        # Fixed behavior policy creates plausible before-action states independent of labels.
        if t%C["budget_period"]==C["budget_period"]-1:
            state=step
    return rows


class Gate(nn.Module):
    def __init__(self,history):
        super().__init__()
        self.history=history
        self.encoder=nn.GRU(4,12,batch_first=True) if history else nn.Linear(4,12)
        self.out=nn.Linear(12,1)

    def forward(self,x):
        vector=self.encoder(x)[0][:,-1] if self.history else F.relu(self.encoder(x[:,-1]))
        return self.out(vector).squeeze(1)


def fit_gates(rows,seed):
    features=torch.tensor(np.stack([r[0] for r in rows]))
    target=torch.tensor([r[1] for r in rows],dtype=torch.float32)
    mu=features[:,-1].mean(0)
    sd=features[:,-1].std(0).clamp_min(1e-5)
    features=(features-mu)/sd
    target=(target-target.mean())/target.std().clamp_min(1e-5)
    gates={}
    for method in ("mlp","gru"):
        torch.manual_seed(seed+1)
        gate=Gate(method=="gru")
        opt=torch.optim.Adam(gate.parameters(),lr=C["controller_lr"])
        for _ in range(C["controller_epochs"]):
            opt.zero_grad(set_to_none=True)
            F.mse_loss(gate(features),target).backward()
            opt.step()
        gates[method]=gate.eval()
    return gates,mu,sd


@torch.no_grad()
def priority(method,h,gates,mu,sd):
    if method in gates:
        return gates[method]((torch.tensor(h)[None]-mu)/sd).item()
    if method=="ema3":
        return 0.5*h[-1,0]+0.3*h[-2,0]+0.2*h[-3,0]
    if method=="wait3":
        return np.min(h[-3:,0])
    return -h[-1,2]


def evaluate(base,stream,method,gates,mu,sd,cutoff,stream_id,adapt_lr):
    x,y,flags=stream
    net=copy.deepcopy(base)
    history=[]
    used=0
    nright=0
    recovery_right=0
    recovery_n=0
    nsteps=0
    quota=C["budget_period"]
    random=np.random.default_rng(1770+stream_id).integers(quota,size=len(x)//quota)
    if DEV.type=="cuda":
        torch.cuda.synchronize()
    t0=time.perf_counter()
    for i,(batch,labels) in enumerate(zip(x,y)):
        z=net(batch)
        entropy,feat=observable(z)
        history.append(feat)
        correct=(z.argmax(1)==labels).sum().item()
        nright+=correct
        if i and flags[i-1] and not flags[i]:
            recovery_right+=correct
            recovery_n+=len(labels)
        slot=i%quota
        if not slot:
            used=0
        if method in ("never","always"):
            apply=method=="always"
        elif method=="random":
            apply=slot==random[i//quota]
        else:
            predicted=priority(method,window(history),gates,mu,sd)
            apply=not used and (predicted>=cutoff or slot==quota-1)
        if apply:
            update(net,entropy,adapt_lr)
            nsteps+=1
            used=1
    if DEV.type=="cuda":
        torch.cuda.synchronize()
    return {"accuracy_pct":100*nright/y.numel(),"steps":nsteps,"originals":y.numel(),
            "recovery_originals":recovery_n,"recovery_accuracy_pct":100*recovery_right/recovery_n,
            "ms_per_batch":1000*(time.perf_counter()-t0)/len(x)}


def run(root,fixed_lr):
    start=time.perf_counter()
    torch.set_num_threads(C["threads"])
    torch.backends.cudnn.deterministic=True
    x,y,order,hashes=source_files(root)
    ncnn=C["classifier_originals"]
    streams=[]
    sources=[]
    def record(ids,role,s=-1):
        for i,raw in enumerate(ids):
            sources.append({"official_batch":1+raw//10000,"row_in_batch":raw%10000,"role":role,
                            "stream":s,"batch_index":i//C["batch"] if s>=0 else ""})
    record(order[:ncnn],"cnn_train")
    size=C["batch"]*C["batches_per_stream"]
    main_streams=C["controller_streams"]+C["validation_streams"]
    for s in range(main_streams+C["calibration_streams"]):
        ids=order[ncnn+s*size:ncnn+(s+1)*size]
        role="controller_train" if s<C["controller_streams"] else "validation"
        record(ids,"calibration" if s>=main_streams else role,s)
        streams.append(stream_data(x,y,ids,s))
    write_csv("sources.csv",sources)
    branch,metrics,summary,times,calibration=[],[],[],[],[]
    for seed in C["seeds"]:
        t0=time.perf_counter()
        base=train_classifier(x,y,order[:ncnn],seed)
        candidates={}
        for lr in C["adapt_lr_grid"]:
            scores=[evaluate(base,streams[s],"random",None,None,None,0,s,lr)["accuracy_pct"]
                    for s in range(main_streams,len(streams))]
            candidates[lr]=float(np.mean(scores))
        adapt_lr=fixed_lr if fixed_lr is not None else max(candidates,key=candidates.get)
        for lr,accuracy in candidates.items():
            calibration.append({"seed":seed,"lr":lr,"mean_calibration_accuracy_pct":accuracy,"selected":int(lr==adapt_lr)})
        training=[]
        for s,stream in enumerate(streams[:main_streams]):
            if s==C["controller_streams"]:
                gates,mu,sd=fit_gates(training,seed)
                thresholds={m:np.quantile([priority(m,r[0],gates,mu,sd) for r in training],.75)
                            for m in ("confidence","wait3","ema3","mlp","gru")}
            rows=branch_stream(base,stream,adapt_lr)
            for h,delta,t,flag,skip,step in rows:
                branch.append({"seed":seed,"split":"controller_train" if s<C["controller_streams"] else "validation",
                    "stream":s,"batch":t,"blur":flag,"skip_future_ce":skip,"step_future_ce":step,"gain_ce":delta})
            if s<C["controller_streams"]:
                training.extend(rows)
                continue
            gains=np.array([r[1] for r in rows])
            summary.append({"seed":seed,"stream":s,"decisions":len(rows),"help_count":int((gains>=C["meaningful_ce"]).sum()),
                            "harm_count":int((gains<=-C["meaningful_ce"]).sum()),"mean_gain_ce":gains.mean(),
                            "oracle_mean_gain_ce":np.maximum(gains,0).mean()})
            for method in ("never","always","random","confidence","ema3","wait3","mlp","gru"):
                result=evaluate(base,stream,method,gates,mu,sd,thresholds.get(method,0),s,adapt_lr)
                metrics.append({"seed":seed,"stream":s,"method":method,**result})
        times.append({"seed":seed,"seconds":time.perf_counter()-t0})
        print(times[-1],flush=True)
        for name,records in [("branches.csv",branch),("metrics.csv",metrics),("headroom.csv",summary),("timing.csv",times),("lr_calibration.csv",calibration)]:
            write_csv(name,records)
    plot_results(branch,metrics)
    (D/"run.json").write_text(json.dumps({"seconds":time.perf_counter()-start,"python":sys.version,"torch":torch.__version__,
        "numpy":np.__version__,"matplotlib":matplotlib.__version__,"platform":platform.platform(),
        "cpu":os.environ.get("PROCESSOR_IDENTIFIER"),"device":torch.cuda.get_device_name(0) if DEV.type=="cuda" else "cpu",
        "input_sha256":hashes,"unique_pixels_source_pool":len(order)},indent=2))


def plot_results(branch,metrics):
    methods=["never","always","random","confidence","ema3","wait3","mlp","gru"]
    names=["Без шагов","Каждый","Случайно","Уверенность","Среднее","Ожидание","MLP","GRU"]
    fig,axes=plt.subplots(1,2,figsize=(12,4.6),width_ratios=[1,1.5])
    for seed in C["seeds"]:
        gain=np.array([r["gain_ce"] for r in branch if r["seed"]==seed and r["split"]=="validation"])
        axes[0].plot(np.sort(gain),np.arange(1,len(gain)+1)/len(gain)*100,label=f"seed {seed}")
    for sign in (-1,1):
        axes[0].axvline(sign*C["meaningful_ce"],linestyle="--",color="grey",linewidth=.9)
    if max(abs(r["gain_ce"]) for r in branch if r["split"]=="validation")<=C["meaningful_ce"]:
        axes[0].set_xticks(np.linspace(-C["meaningful_ce"],C["meaningful_ce"],5))
    axes[0].set(xlabel="CE(пропуск) − CE(шаг), нат / изображение",ylabel="Накопленная доля решений, %",title="Польза одного шага")
    axes[0].legend()
    for seed in C["seeds"]:
        values=[np.mean([r["accuracy_pct"] for r in metrics if r["seed"]==seed and r["method"]==m]) for m in methods]
        axes[1].plot(names,values,marker="o",label=f"seed {seed}")
    axes[1].tick_params(axis="x",rotation=27)
    axes[1].set(ylabel="Точность до решения, %",title="Политика на целом потоке (среднее 3 потоков)")
    axes[1].set_xlabel("Правило обновления")
    for ax in axes:
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(D/"pilot.png",dpi=160)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",required=True,type=Path)
    parser.add_argument("--fixed-lr",type=float,default=None)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    if args.out:
        D=args.out
        D.mkdir(parents=True,exist_ok=True)
    run(args.data,args.fixed_lr)
