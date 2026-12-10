import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent


def save(path,rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def main(folder):
    c=json.loads((HERE/"config.json").read_text())
    def read(file):
        with (folder/file).open(encoding="utf-8") as f:
            return list(csv.DictReader(f))
    metrics=read("metrics.csv")
    branch=read("branches.csv")
    summary,headroom,paired,conditions=[],[],[],[]
    modes=[c["primary"],c["secondary"]]
    for mode in modes:
        rows=[r for r in metrics if r["mode"]==mode]
        for seed in c["seeds"]:
            for method in sorted(set(r["method"] for r in rows)) + ["selected_simple"]:
                block=[r for r in rows if r["seed"]==str(seed) and r["method"]==(r["simple_policy"] if method=="selected_simple" else method)]
                right=sum(int(r["correct"]) for r in block)
                images=sum(int(r["images"]) for r in block)
                summary.append(dict(mode=mode,seed=seed,method=method,correct=right,images=images,accuracy_pct=100*right/images,
                                    steps=sum(int(r["steps"]) for r in block)))
        for kind in ("blur","dark","pooled"):
            selected=[r for r in branch if r["mode"]==mode and (r["corruption"]==kind or kind=="pooled")]
            gains=np.array([float(r["gain_ce"]) for r in selected])
            headroom.append(dict(mode=mode,corruption=kind,positions=len(selected)//len(c["seeds"]),model_positions=len(selected),
                                 help=int((gains>=c["threshold_ce"]).sum()),harm=int((gains<=-c["threshold_ce"]).sum()),
                                 oracle_mean_ce=float(np.maximum(gains,0).mean())))
        for stream in sorted(set(r["stream"] for r in rows)):
            block=[r for r in rows if r["stream"]==stream]
            for m in ("selected_simple","never"):
                diffs=[]
                for seed in c["seeds"]:
                    local={r["method"]:r for r in block if int(r["seed"])==seed}
                    gru=local["gru"]
                    against=local[gru["simple_policy"] if m=="selected_simple" else m]
                    diffs.append(int(gru["correct"])-int(against["correct"]))
                paired.append(dict(mode=mode,corruption=block[0]["corruption"],stream=stream,against=m,
                                   gains_count_seed_137=diffs[0],gains_count_seed_251=diffs[1],gains_count_seed_509=diffs[2],
                                   mean_delta_pp=np.mean(diffs)*100/int(block[0]["images"])))
        vs=[r for r in paired if r["mode"]==mode and r["against"]=="selected_simple"]
        blur=np.array([r["mean_delta_pp"] for r in vs if r["corruption"]=="blur"])
        dark=np.array([r["mean_delta_pp"] for r in vs if r["corruption"]=="dark"])
        rng=np.random.default_rng(90639)
        boot=(rng.choice(blur,(10000,4)).mean(1)+rng.choice(dark,(10000,4)).mean(1))/2
        conditions.append(dict(mode=mode,delta_gru_simple_pp=(blur.mean()+dark.mean())/2,
                               bootstrap_low=np.quantile(boot,.025),bootstrap_high=np.quantile(boot,.975),
                               positive_blur_streams=int((blur>0).sum()),positive_dark_streams=int((dark>0).sum())))
    for name,records in (("summary.csv",summary),("headroom.csv",headroom),("paired_by_stream.csv",paired),("conditions.csv",conditions)):
        save(folder/name,records)
    fig,axes=plt.subplots(1,2,figsize=(11.0,4.1),layout="constrained",sharey=True)
    for mode,ax in zip(modes,axes):
        for k,kind in enumerate(("blur","dark")):
            filtered=[r for r in paired if r["mode"]==mode and r["against"]=="selected_simple" and r["corruption"]==kind]
            ax.scatter(np.full(4,k)+np.linspace(-.12,.12,4),[r["mean_delta_pp"] for r in filtered],s=35,color=["#34758b","#ae6e35"][k])
        ax.axhline(1,ls="--",lw=1.2,color="#666",label="Порог +1 п.п.")
        ax.axhline(0,lw=.8,color="#222")
        ax.grid(axis="y",alpha=.15)
        ax.set(xticks=[0,1],xticklabels=["Размытие","Затемнение"],xlim=(-.45,1.45),xlabel="Искажение в потоке",
               title={"batch_bn":"Статистики текущей партии","source_bn":"Статистики обучения"}[mode])
    axes[0].set_ylabel("GRU минус простое правило, п.п.")
    axes[1].legend(frameon=False)
    fig.suptitle("Преимущество GRU при 4 шагах на 16 партий\nТочка — отдельный поток, среднее по трём инициализациям")
    fig.savefig(folder/"comparison.png",dpi=160)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=HERE)
    main(p.parse_args().data)
