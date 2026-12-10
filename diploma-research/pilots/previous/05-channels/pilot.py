"""MNIST channel-reset experiment. Run with --data pointing to the two official training IDX files."""
import argparse
import copy
import csv
import gzip
import hashlib
import json
import os
import platform
import struct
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


def csv_out(name, rows):
    with (D / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def read_data(root):
    checksums = {}
    arrays = []
    for filename, expected, header in [
        ("train-images-idx3-ubyte.gz", "f68b3c2dcbeaaa9fbdd348bbdeb94873", (2051,60000,28,28)),
        ("train-labels-idx1-ubyte.gz", "d53e105ee54ea40749a09fcbcd1e9432", (2049,60000)),
    ]:
        blob = (root / filename).read_bytes()
        assert hashlib.md5(blob).hexdigest() == expected
        checksums[filename] = hashlib.sha256(blob).hexdigest()
        raw = gzip.decompress(blob)
        assert struct.unpack_from(">" + "I"*len(header), raw) == header
        arrays.append(np.frombuffer(raw, np.uint8, offset=len(header)*4).reshape(header[1:]))
    images, labels = arrays
    assert labels.min() == 0 and labels.max() == 9
    _, keep = np.unique([hashlib.sha256(x).digest() for x in images], return_index=True)
    rng = np.random.default_rng(C["split_seed"])
    sets = {"train": [], "buffer": [], "validation": []}
    rare = np.zeros(len(labels), bool)
    for label in range(10):
        ids = rng.permutation(keep[labels[keep] == label])
        pos = 0
        for setname, n in zip(sets, [C["source_per_class"],C["buffer_per_class"],C["validation_per_class"]]):
            chosen = ids[pos:pos+n]
            sets[setname].extend(chosen)
            if setname != "validation":
                rare[chosen[:round(n*C["rare_fraction"])]] = True
            pos += n
    records = []
    for key, ids in sets.items():
        sets[key] = rng.permutation(ids)
        for i in sets[key]:
            records.append({"mnist_train_row":i,"class":labels[i],"split":key,"inverted_for_training_or_selection":int(rare[i]) if key != "validation" else ""})
    csv_out("sources.csv",records)
    return images, torch.from_numpy(labels.copy()).long(), sets, rare, checksums, len(keep)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.lower = nn.Sequential(nn.Conv2d(1,12,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                                   nn.Conv2d(12,20,3,padding=1),nn.ReLU(),nn.MaxPool2d(2))
        self.final_conv = nn.Conv2d(20,100,3,padding=1)
        self.head = nn.Linear(900,10)

    def features(self, x):
        return F.relu(self.final_conv(self.lower(x)))

    def forward(self, x):
        return self.head(self.features(x).flatten(1))


def stripe(x):
    bg = (torch.arange(x.shape[-1],device=x.device) % 4 < 2).float()[None,None,None,:] * 0.55
    return x + (1-x)*bg


def transformed(raw, ids, rare):
    x = raw[ids].clone()
    m = rare[ids]
    x[m] = 1-x[m]
    return x


@torch.no_grad()
def score(model, x, y):
    pred = torch.cat([model(batch).argmax(1) for batch in x.split(128)])
    return (pred==y).double().mean().item()*100


@torch.no_grad()
def diagnostics(model, x, y, count=100):
    activation, harm = [], []
    # The final classifier is linear. Subtracting one channel's logit contribution
    # exactly reproduces setting its entire feature map to zero.
    for batch, target in zip(x.split(128), y.split(128)):
        f = model.features(batch).flatten(2)
        logits = model.head(f.flatten(1))
        effect = torch.einsum("ncs,kcs->nck",f[:,:count],model.head.weight.reshape(10,100,9)[:,:count])
        occluded = F.cross_entropy((logits[:,None]-effect).reshape(-1,10),
                                   target[:,None].expand(-1,count).reshape(-1),reduction="none").reshape(-1,count)
        activation.append(f.mean(2))
        harm.append(occluded-F.cross_entropy(logits,target,reduction="none")[:,None])
    return torch.cat(activation),torch.cat(harm)


def tail(harm):
    return harm.topk(max(1,round(len(harm)*C["tail_fraction"])),dim=0).values.mean(0)


def ranks_with_ties(x):
    values=x.detach().cpu().numpy()
    _,inverse,counts=np.unique(values,return_inverse=True,return_counts=True)
    return (np.cumsum(counts)-(1+counts)/2)[inverse]


@torch.no_grad()
def selection_cost(model,x,y):
    def activation_p99():
        act=torch.cat([model.features(batch).mean((2,3)) for batch in x.split(128)])
        return torch.quantile(act,.99,dim=0)
    def timing(fn):
        samples=[]
        for _ in range(6):
            t=time.perf_counter()
            fn().cpu()
            samples.append((time.perf_counter()-t)*1000)
        return float(np.median(samples[1:]))
    return {"p99_ms":timing(activation_p99),"exact_first10_ms":timing(lambda:tail(diagnostics(model,x,y,10)[1])),
            "exact_all100_ms":timing(lambda:tail(diagnostics(model,x,y)[1]))}


def train_batch(net, opt, x, y):
    opt.zero_grad(set_to_none=True)
    F.cross_entropy(net(x),y).backward()
    opt.step()


def run(data_dir):
    start = time.perf_counter()
    torch.set_num_threads(C["threads"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.deterministic = True
    images, y, sets, rare, hashes, unique = read_data(data_dir)
    raw = F.avg_pool2d(torch.from_numpy(images.copy())[:,None].float().div_(255),2)
    train, buf, val = sets.values()
    xb, yb = transformed(raw,buf,rare).to(device), y[buf].to(device)
    val_x, val_y = raw[val].to(device), y[val].to(device)
    style_x = {"common":val_x, "rare":1-val_x, "new":stripe(val_x)}
    xt, yt = transformed(raw,train,rare).to(device), y[train].to(device)
    rowgen = np.random.default_rng(C["batch_order_seed"])
    epochs = [rowgen.permutation(len(train)) for _ in range(C["epochs"])]
    stream = rowgen.integers(len(train),size=(C["adapt_steps"], C["batch"]))
    # Applying stripes only to common examples preserves the original rare frequency.
    new = (rowgen.random(stream.shape)<C["new_fraction"]/(1-C["rare_fraction"])) & ~rare[train[stream]]
    metrics, patches, channels, stability, times = [], [], [], [], []
    for seed in C["seeds"]:
        t0=time.perf_counter()
        torch.manual_seed(seed)
        base = Net().to(device)
        opt = torch.optim.Adam(base.parameters(),lr=C["lr"])
        for epoch in epochs:
            for idx in np.array_split(epoch,len(epoch)//C["batch"]):
                train_batch(base,opt,xt[idx],yt[idx])
        prep=time.perf_counter()
        act,harm = diagnostics(base,xb,yb)
        importance = {"mean":act.mean(0), "p99":torch.quantile(act,0.99,dim=0), "tail":tail(harm)}
        held = diagnostics(base,style_x["rare"],val_y)[1]
        for ch in range(100):
            channels.append({"seed":seed,"channel":ch,"mixed_tail_CE":importance["tail"][ch].item(),
                "mean_activation":importance["mean"][ch].item(),"p99_activation":importance["p99"][ch].item(),
                "buffer_rare_mean_delta_CE":harm[rare[buf],ch].mean().item(),"new_sources_rare_mean_delta_CE":held[:,ch].mean().item()})
        half = len(harm)//2
        r1,r2 = tail(harm[:half]),tail(harm[half:])
        overlap = len(set(r1.argsort()[:5].tolist()) & set(r2.argsort()[:5].tolist()))
        ranks = ranks_with_ties
        stability.append({"seed":seed,"low5_overlap_across_buffer_halves":overlap,
            "rank_correlation_halves":np.corrcoef(ranks(r1),ranks(r2))[0,1],
            "rank_correlation_buffer_rare_to_new_rare":np.corrcoef(ranks(harm[rare[buf]].mean(0)),ranks(held.mean(0)))[0,1],
            "zero_activation_channels":int((act.amax(0)==0).sum()),"zero_tail_channels":int((importance["tail"]==0).sum())})
        budget=selection_cost(base,xb,yb)
        for style, values in style_x.items():
            metrics.append({"seed":seed,"method":"reference","step":-1,"style":style,"accuracy_pct":score(base,values,val_y),"originals":len(val)})
        end_diag=time.perf_counter()
        for method in ["none","mean","p99","tail"]:
            net = copy.deepcopy(base)
            if method != "none":
                choose = importance[method].argsort()[:C["reset_channels"]]
                torch.manual_seed(seed+1000)
                fresh = nn.Conv2d(20,100,3,padding=1).to(device)
                with torch.no_grad():
                    net.final_conv.weight[choose]=fresh.weight[:len(choose)]
                    net.final_conv.bias[choose]=fresh.bias[:len(choose)]
                    net.head.weight.view(10,100,9)[:,choose] = 0
                patches.append({"seed":seed,"method":method,"channel_ids":" ".join(map(str,choose.tolist()))})
            opt = torch.optim.Adam(net.parameters(),lr=C["lr"])
            for step in range(C["adapt_steps"]+1):
                if step in (0,100,300):
                    for style, values in style_x.items():
                        metrics.append({"seed":seed,"method":method,"step":step,"style":style,
                            "accuracy_pct":score(net,values,val_y),"originals":len(val)})
                if step == C["adapt_steps"]:
                    break
                idx=stream[step]
                x = xt[idx].clone()
                x[new[step]]=stripe(x[new[step]])
                train_batch(net,opt,x,yt[idx])
        times.append({"seed":seed,"initial_training_sec":prep-t0,"diagnostics_sec":end_diag-prep,
                      "four_continuations_sec":time.perf_counter()-end_diag,**budget})
        print(seed, times[-1], flush=True)
        for name,values in [("metrics.csv",metrics),("channels.csv",channels),("selection.csv",patches),
                           ("stability.csv",stability),("timing.csv",times)]:
            csv_out(name,values)
    fig,axes=plt.subplots(1,3,figsize=(12,4),sharex=True,sharey=True)
    names={"none":"Без сброса","mean":"Средняя активация","p99":"99-й процентиль","tail":"Вред, верхние 2%"}
    markers=["o","s","^","D"]
    for ax,seed in zip(axes,C["seeds"]):
        for (method,name),marker in zip(names.items(),markers):
            rows=[r for r in metrics if r["seed"]==seed and r["method"]==method]
            points=[[r["accuracy_pct"] for r in rows if r["style"]==sty] for sty in ("new","rare")]
            ax.plot(*points,marker=marker,alpha=.8,lw=1,label=name)
        ax.set_title(f"Инициализация {seed}")
        ax.set_xlabel("Новый стиль, точность (%)")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Редкий стиль, точность (%)")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=4,frameon=False)
    fig.suptitle("После вмешательства и через 100 и 300 шагов")
    fig.tight_layout(rect=[0,.09,1,.97])
    fig.savefig(D/"pilot.png",dpi=155)
    (D/"run.json").write_text(json.dumps({"seconds":time.perf_counter()-start,"torch":torch.__version__,
        "numpy":np.__version__,"python":sys.version,"matplotlib":matplotlib.__version__,"platform":platform.platform(),
        "cpu":os.environ.get("PROCESSOR_IDENTIFIER"),"device":torch.cuda.get_device_name(0) if device.type=="cuda" else "cpu",
        "input_sha256":hashes,"unique_pixels_training_pool":unique,
        "train_rare":int(rare[train].sum()),"selection_rare":int(rare[buf].sum()),"adapt_new_views":int(new.sum())},indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,required=True)
    run(parser.parse_args().data)
