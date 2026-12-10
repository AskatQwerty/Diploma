"""Inspect only the numeric Deep4ge manifest and one generated trajectory."""
import csv
import io
import hashlib
import urllib.request


BASE="https://raw.githubusercontent.com/SigmaJahan/deep4ge/v1.0.0/"


def load(path):
    with urllib.request.urlopen(BASE+path,timeout=90) as f:
        data=f.read()
    sha=hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
    return list(csv.DictReader(io.StringIO(data.decode("utf8")))),sha


if __name__=="__main__":
    m,sha=load("data/manifest.csv")
    assert sha=="6f3e154f9e8e71429e14aa2e8158536da0fcbb8a"
    s,sha=load(m[0]["csv_path"])
    assert sha=="025dabef743f2a0077f7b9ca416dfc00dd481b08"
    print("Runs, programs, epochs:", len(m),len({r["so_id"] for r in m}),sum(int(r["num_epochs"]) for r in m))
    print("First trajectory: epochs, fields, blank/NaN fields:",len(s),len(s[0]),
          sum(v.strip().lower() in {"","nan"} for r in s for v in r.values()))
    print("First epoch: index, train loss/acc, validation loss/acc, adjusted LR:",
          [s[0][k] for k in ["epoch","train_loss","train_acc","val_loss","val_acc","adjusted_lr"]])
