"""Replay a saved decision trace or run the fitted pilot controller on an operator's image directory."""
import argparse
import csv
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import recheck as experiment


NAMES=("самолёт","автомобиль","птица","кошка","олень","собака","лягушка","лошадь","корабль","грузовик")


def saved():
    with (experiment.HERE/"demo_trace.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            print(f"Партия {int(row['batch'])+1:2}. Уверенность {float(row['mean_confidence']):.3f}. "
                  f"{'Обновление' if int(row['step']) else 'Пропуск'}. Верно {row['correct']} из {row['images']}.")


def frames(folder,weights):
    paths=sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg",".jpeg",".png",".bmp"})
    size=experiment.C["images_per_batch"]
    if len(paths)<size or len(paths)%size:
        raise ValueError(f"Ожидается положительное число полных партий по {size} изображений. Получено {len(paths)}.")
    state=torch.load(weights,map_location="cpu",weights_only=True)
    cnn=experiment.old.CNN().to(experiment.old.DEV)
    cnn.load_state_dict(state["cnn"])
    cnn.eval().requires_grad_(False)
    for layer in cnn.modules():
        if isinstance(layer,torch.nn.BatchNorm2d):
            layer.requires_grad_(True)
    cnn=experiment.norm_mode(cnn,"batch_bn")
    controller=experiment.Gate(True)
    controller.load_state_dict(state["gru"])
    controller.eval()
    history=[]
    used=False
    for begin in range(0,len(paths),size):
        selected=paths[begin:begin+size]
        pixels=[]
        for path in selected:
            with Image.open(path) as f:
                rgb=f.convert("RGB").resize((32,32),Image.Resampling.BILINEAR)
                pixels.append(np.array(rgb))
        batch=experiment.old.normalize(torch.tensor(np.stack(pixels)).permute(0,3,1,2).to(experiment.old.DEV))
        predicted=cnn(batch)
        entropy,values=experiment.observe(predicted,batch)
        history.append(values)
        t=begin//size
        if not t%experiment.C["period"]:
            used=False
        with torch.no_grad():
            h=torch.tensor(experiment.old.window(history))[None]
            preference=float(controller((h-state["mean"])/state["sd"]).item())
        act=experiment.decide("gru",t,used,preference,state["threshold"],None)
        if act:
            experiment.old.update(cnn,entropy,state["lr"])
            used=True
        print(f"Партия {t+1}. Средняя уверенность {values[2]:.3f}. {'Обновление' if act else 'Пропуск'}.")
        for path,label in zip(selected,predicted.argmax(1).cpu().tolist()):
            print(f"  {path.name}: {NAMES[label]}")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--frames",type=Path)
    p.add_argument("--weights",type=Path)
    args=p.parse_args()
    if bool(args.frames)!=bool(args.weights):
        p.error("--frames and --weights must be supplied together")
    if args.frames:
        frames(args.frames,args.weights)
    else:
        saved()
