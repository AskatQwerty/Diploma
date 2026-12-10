"""Fetch the two training LMDBs only. The test portion is outside both ranges."""
import argparse
import hashlib
import json
import struct
import urllib.request
from pathlib import Path

C=json.loads(Path(__file__).with_name("config.json").read_text())


def fetch(url, path, headers=None):
    if not path.exists():
        req=urllib.request.Request(url,headers=headers or {})
        with urllib.request.urlopen(req,timeout=180) as res:
            if headers and res.status!=206:
                raise ValueError("Server did not return a byte range")
            data=res.read()
        path.write_bytes(data)


def prepare(folder):
    folder.mkdir(parents=True,exist_ok=True)
    base="https://huggingface.co/datasets/FahNos/TextZoom_dataset/resolve/"
    url=base+C["dataset_revision"]+"/scene-text-telescope-data.zip"
    for shard in ["train1","train2"]:
        start,end,size=C["range_"+shard]
        part=folder/(shard+".member")
        fetch(url+"?shard="+shard,part,{"Range":f"bytes={start}-{end}"})
        data=part.read_bytes()
        assert len(data)==end-start+1 and data[:4]==b"PK\x03\x04"
        name,extra=struct.unpack_from("<HH",data,26)
        assert data[30:30+name].decode()==shard+"/data.mdb"
        at=30+name+extra
        assert struct.unpack_from("<H",data,8)[0]==0
        payload=data[at:at+size]
        import zlib
        assert zlib.crc32(payload)==struct.unpack_from("<I",data,at+size+4)[0]
        assert hashlib.sha256(payload).hexdigest()==C["mdb_sha256"][shard]
        (folder/(shard+".mdb")).write_bytes(payload)
    model=folder/"rec.onnx"
    fetch(C["model_url"],model)
    assert hashlib.sha256(model.read_bytes()).hexdigest()==C["model_sha256"]


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    prepare(p.parse_args().folder)
