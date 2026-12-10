"""Generate paired shapes, train on fixed budgets, evaluate only on validation IDs."""
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import PIL
from PIL import Image, ImageDraw
import torch
from torch import nn
import torch.nn.functional as F

OUT = Path(__file__).resolve().parent
C = json.loads((OUT / "config.json").read_text())
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N, V = C["train_objects"], C["validation_objects"]
S = C["image_size"]
CLASSES = ["triangle", "square", "rectangle", "trapezoid", "pentagon", "hexagon",
           "star", "plus", "arrow", "ell"]


def regular(n):
    a = np.arange(n) * 2 * np.pi / n - np.pi / 2
    return np.column_stack([np.cos(a), np.sin(a)])


def shape(k):
    square = np.array([[-1,-1],[1,-1],[1,1],[-1,1]])
    if k == 0: return regular(3)
    if k == 1: return square
    if k == 2: return square * [1,.48]
    if k == 3: return np.array([[-.45,-1],[.45,-1],[1,1],[-1,1]])
    if k in (4,5): return regular(k+1)
    if k == 6: return regular(10) * np.tile([1,.42], 5)[:,None]
    if k == 7:
        return np.array([[-.32,-1],[.32,-1],[.32,-.32],[1,-.32],[1,.32],[.32,.32],
                         [.32,1],[-.32,1],[-.32,.32],[-1,.32],[-1,-.32],[-.32,-.32]])
    if k == 8:
        return np.array([[-1,-.38],[.1,-.38],[.1,-.85],[1,0],[.1,.85],[.1,.38],[-1,.38]])
    return np.array([[-.8,-1],[-.16,-1],[-.16,.35],[.85,.35],[.85,1],[-.8,1]])


def make_objects():
    rng = np.random.default_rng(C["generator_seed"])
    x, y = np.meshgrid(np.arange(S), np.arange(S))
    textures = []
    for t in range(10):
        a = (t%5) * np.pi/5
        textures.append(np.cos((x*np.cos(a) + y*np.sin(a)) * (1.4 if t < 5 else .72)))
    textures = np.stack(textures)
    images = np.empty((N+V,4,S,S), np.uint8)
    meta = []
    style = np.empty((N+V,4), int)
    # The final range is reserved before sampling any views.
    for i in range(N+V):
        k = i % 10
        pt = shape(k).astype(float)
        pt += rng.normal(0,.045,pt.shape)
        a = rng.uniform(-.32,.32)
        pt = pt @ np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
        pt = pt * rng.uniform(8.7,12.2,size=2) + rng.uniform(14.5,17.5,size=2)
        im = Image.new("L", (S*3,S*3))
        ImageDraw.Draw(im).polygon([tuple(v) for v in (pt*3)], fill=255)
        mask = np.asarray(im.resize((S,S),Image.Resampling.LANCZOS)) / 255.
        if i < N:
            first = k if rng.random()<C["teacher_class_background_match"] else (k+rng.integers(1,10))%10
            other = rng.choice(np.delete(np.arange(10),first),3,replace=False)
            ts = np.r_[first,other]
        else:
            ts = [k,(k+1)%10,rng.integers(10),(k+5)%10]
        style[i] = ts
        base, contrast, fg = rng.uniform(58,95),rng.uniform(26,40),rng.uniform(163,206)
        for j,t in enumerate(ts):
            tex = np.roll(textures[t],i%S,axis=0)
            images[i,j] = np.clip((base+contrast*tex)*(1-mask)+fg*mask,0,255).astype(np.uint8)
        meta.append([i,"train" if i<N else "validation",CLASSES[k],*ts,hashlib.sha256(pt.tobytes()).hexdigest()])
    write("objects.csv",["object_id","split","shape","texture_0","texture_1","texture_2","texture_3","geometry_sha256"],meta)
    assert len(set(row[-1] for row in meta))==N+V
    return torch.from_numpy(images).to(DEVICE),torch.arange(N+V,device=DEVICE)%10


def model(width,seed):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Conv2d(1,width,5,stride=2,padding=2),nn.ReLU(),
        nn.Conv2d(width,2*width,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
        nn.Conv2d(2*width,3*width,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
        nn.Flatten(),nn.Linear(3*width*16,64),nn.ReLU(),nn.Linear(64,10)).to(DEVICE)


def batch_order(seed):
    rng = np.random.default_rng(seed)
    for part in np.array_split(rng.permutation(N),N//C["batch"]):
        yield torch.as_tensor(part,device=DEVICE)


def pixels(x):
    return (x.float().unsqueeze(1)/127.5)-1


def cache(model_,x):
    with torch.no_grad():
        return torch.cat([model_(pixels(z.flatten(0,1))).reshape(len(z),4,10)
                          for z in x.split(C["batch"])])


def write(name,header,rows):
    with (OUT/name).open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(header); w.writerows(rows)


def run():
    started=time.perf_counter()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    x,y=make_objects()
    net=model(24,C["teacher_seed"])
    opt=torch.optim.Adam(net.parameters(),lr=C["learning_rate"])
    for e in range(C["teacher_epochs"]):
        for b in batch_order(C["teacher_seed"]+e):
            loss=F.cross_entropy(net(pixels(x[b,0])),y[b])
            opt.zero_grad(); loss.backward(); opt.step()
    logits=cache(net,x)
    a,b=torch.triu_indices(10,10,offset=1,device=DEVICE)
    eligible=(y[:,None]!=a)&(y[:,None]!=b)
    d=logits[:,:,a]-logits[:,:,b]
    stable=((d.min(1).values>0)|(d.max(1).values<0))&eligible
    count=stable.sum(1)
    rank=lambda v: v.masked_fill(~eligible,-torch.inf).argsort(1,descending=True).argsort(1)
    gap=rank(d[:,0].abs())<count[:,None]
    torch.manual_seed(331)
    rand=rank(torch.rand_like(d[:,0]))<count[:,None]
    correct=logits.argmax(2).eq(y[:,None])
    diag=[]
    for i in range(N,N+V):
        diag.append([i,int(count[i]),int((stable[i]&gap[i]).sum()),int(correct[i].all()),
                     int((stable[i]==gap[i]).all()),int(correct[i].sum())])
    write("diagnostic.csv",["id","stable_of_36","shared_with_gap","correct_all_4",
                            "identical_to_gap","correct_views"],diag)
    T=C["temperature"]
    probs=(logits/T).softmax(2).mean(1)
    indices=np.arange(V)
    # Per-class permutations reserve exactly the requested group counts.
    positions=np.empty(V,int)
    for k in range(10):
        group=indices[indices%10==k]
        positions[group]=np.random.default_rng(900+k).permutation(len(group))
    metrics=[]; groups=[]; predictions=[]
    for seed in C["student_seeds"]:
        for method in C["methods"]:
            student=model(10,seed)
            opt=torch.optim.Adam(student.parameters(),lr=C["learning_rate"])
            for e in range(C["student_epochs"]):
                views=torch.as_tensor(np.random.default_rng(seed+1000*e).integers(4,size=N),device=DEVICE)
                for ids in batch_order(seed+10*e):
                    pred=student(pixels(x[ids,views[ids]]))
                    loss=F.cross_entropy(pred,y[ids])
                    if method in ["mean_kd","object_weight"]:
                        kl=F.kl_div(F.log_softmax(pred/T,1),probs[ids],reduction="none").sum(1)*T*T
                        if method=="object_weight": kl=kl*count[ids]/36
                        loss=loss+C["distillation_weight"]*kl.mean()
                    if method in ["gap","stable","random"]:
                        m={"gap":gap,"stable":stable,"random":rand}[method][ids]
                        z=(pred[:,a]-pred[:,b])*d[ids,0].sign()
                        pair=(F.softplus(-z)*m).sum(1)/count[ids].clamp(min=1)
                        loss=loss+C["distillation_weight"]*pair.mean()
                    opt.zero_grad(); loss.backward(); opt.step()
            scores=cache(student,x[N:]).argmax(2).cpu().numpy()
            for rate in C["validation_match_rates"]:
                match=positions<(V//10)*rate
                ok=scores[indices,(~match).astype(int)]==indices%10
                acc=[]
                for k in range(10):
                    for flag in [False,True]:
                        within=(indices%10==k)&(match==flag)
                        acc.append(ok[within].mean())
                        groups.append([seed,method,rate,k,int(flag),within.sum(),acc[-1]])
                metrics.append([seed,method,rate,V,ok.mean(),min(acc)])
            independent=(scores[:,2]==indices%10).mean()
            metrics.append([seed,method,"independent",V,independent,""])
            predictions.extend([seed,method,int(i+N),*s] for i,s in enumerate(scores))
            print(seed,method,round(independent,3),flush=True)
    write("metrics.csv",["seed","method","matched_fraction","objects","accuracy","worst_group_accuracy"],metrics)
    write("groups.csv",["seed","method","matched_fraction","class","matched","objects","accuracy"],groups)
    write("predictions.csv",["seed","method","id","matched_pred","reverse_pred","independent_pred","alternate_pred"],predictions)
    fig,ax=plt.subplots(figsize=(8,4.8))
    for method in C["methods"]:
        vals=np.array([[r[-1] for r in metrics if r[1]==method and r[2]==rate] for rate in C["validation_match_rates"]])*100
        ax.errorbar(np.array(C["validation_match_rates"])*100,vals.mean(1),yerr=vals.std(1),marker="o",capsize=3,label=method)
    ax.set(xlabel="Доля совпадающих фонов в валидации, %",ylabel="Точность худшей из 20 групп, %",title="Одинаковые бюджеты обучения, среднее ± SD по 3 запускам")
    ax.legend(ncol=3); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(OUT/"chart.png",dpi=160)
    meta={"seconds":round(time.perf_counter()-started,1),"python":platform.python_version(),
          "torch":torch.__version__,"numpy":np.__version__,"pillow":PIL.__version__,"matplotlib":matplotlib.__version__,
          "device":torch.cuda.get_device_name() if DEVICE=="cuda" else "cpu",
          "images_sha256":hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest()}
    (OUT/"run.json").write_text(json.dumps(meta,indent=2))

if __name__=="__main__":
    run()
