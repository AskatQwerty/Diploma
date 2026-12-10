"""Show a recorded numeric case or run the fitted one-patch policy on a user's own word."""
import argparse
import csv
from pathlib import Path
import numpy as np
import onnxruntime as ort
from PIL import Image
import torch
import pilot as p


def replay(shard,record):
    with (p.ROOT/"choices.csv").open() as f:
        rows=[r for r in csv.DictReader(f) if r["shard"]==shard and int(r["id"])==record
              and r["fusion"]=="optional" and r["method"] in ["confidence","disagreement"]]
    if not rows: raise SystemExit("ID отсутствует в валидации основного пилота.")
    for r in rows:
        x=p.XS[int(r["window"])]
        print(f"{r['method']}: x=[{x}, {x+p.WIDTH}), y=[0, 32); принято={r['accepted']}; "
              f"вся строка верна {r['base_correct']} -> {r['final_correct']}; "
              f"пропуски {r['base_deleted']} -> {r['end_deleted']}")


def local(args):
    files=["demo_character.npz","demo_word.npz","demo_restoration.npz"]
    if not all((args.cache/f).is_file() for f in files):
        raise SystemExit("Сначала запустите pilot.py на своём кэше или выполните demo.py fit КЭШ.")
    if p.sha((args.cache/"rec.onnx").read_bytes())!=p.C["model_sha256"]: raise ValueError("Unexpected model")
    options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
    session=ort.InferenceSession(str(args.cache/"rec.onnx"),sess_options=options,providers=["CPUExecutionProvider"])
    def calibration(name):
        with np.load(args.cache/f"demo_{name}.npz",allow_pickle=False) as z:
            mu,sd,w=z["mu"],z["sd"],z["w"]
        def score(x):
            a=np.column_stack([np.ones(len(x)),(np.asarray(x)-mu)/sd])
            return 1/(1+np.exp(-np.clip(a@w,-30,30)))
        return score
    def read_file(path,size):
        return np.asarray(Image.open(path).convert("RGB").resize(size,Image.Resampling.BICUBIC))
    lr=read_file(args.image,(128,32)); net=p.restoration_model()
    with np.load(args.cache/"demo_restoration.npz",allow_pickle=False) as z:
        net.load_state_dict({k:torch.from_numpy(z[k]) for k in z.files})
    with torch.no_grad():
        v=torch.from_numpy(lr.copy()).permute(2,0,1).float()[None]/255
        sr=((v+net(v)).clamp(0,1)*255).round().byte()[0].permute(1,2,0).numpy()
    low,rest=p.recognize(session,[lr,sr])
    j=p.locations(low,rest,None,calibration("character"))[args.method]; x=p.XS[j]
    print(f"Первое чтение: {low['text']!r}. Запрошено окно x=[{x},{x+p.WIDTH}), y=[0,32) из 128 x 32.")
    if args.patch is None:
        print("Снимите именно указанную часть слова и повторите команду с --patch ФОТО_УЧАСТКА.")
        return
    patch=read_file(args.patch,(p.WIDTH,32)); composite=lr.copy(); composite[:,x:x+p.WIDTH]=patch
    candidate=p.recognize(session,[p.fuse(lr,composite,x)])[0]
    scores=calibration("word")([p.word_features(low),p.word_features(candidate)])
    accepted=bool(scores[1]>scores[0])
    print(f"Принят новый результат: {accepted}. Итог: {(candidate if accepted else low)['text']!r}.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(); cmds=parser.add_subparsers(dest="action",required=True)
    r=cmds.add_parser("replay"); r.add_argument("shard"); r.add_argument("record",type=int)
    t=cmds.add_parser("fit"); t.add_argument("cache",type=Path)
    live=cmds.add_parser("image");live.add_argument("cache",type=Path);live.add_argument("image",type=Path)
    live.add_argument("--patch",type=Path);live.add_argument("--method",choices=["disagreement","confidence"],default="disagreement")
    a=parser.parse_args()
    if a.action=="replay": replay(a.shard,a.record)
    elif a.action=="fit":
        # Rebuild local-only parameters. Preserve the report's main validation outputs.
        root=p.ROOT
        p.ROOT=a.cache/"demo_fit"; p.ROOT.mkdir(parents=True,exist_ok=True)
        items,_=p.load_data(a.cache)
        p.simulate([s for s in items if s["role"]!="validation"],a.cache,save_demo=True)
        p.ROOT=root
    else: local(a)
