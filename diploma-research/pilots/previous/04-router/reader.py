"""Decode only the pinned RouterBench dataframe into inert records and arrays."""
import hashlib
import pickle
from pathlib import Path

import numpy as np

SHA = "ba4f77f19517610a707c374e99322d7750c30fc4ae7ff5527888595a1e65d36d"


class Node:
    def __init__(self, *args):
        self.args = args

    def __setstate__(self, state):
        self.state = state


class InertReader(pickle.Unpickler):
    """Pickle references always become our own inert classes, never imports."""
    def find_class(self, module, name):
        if not name.isidentifier():
            raise ValueError(name)
        return type(name, (Node,), {})


def decode(path):
    with Path(path).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("Unexpected RouterBench SHA-256")
        f.seek(0)
        return InertReader(f).load()


def array(node):
    if hasattr(node, "state"):
        _, shape, dtype, fortran, values = node.state
        assert dtype.args[0] == "O8" and isinstance(values, list)
        data = np.empty(len(values), dtype=object)
        data[:] = values
        return data.reshape(shape, order="F" if fortran else "C")
    data, dtype, shape, order = node.args
    assert dtype.args[0] in {"f8", "i8", "i4", "f4"} and order in {"C", "F"}
    return np.frombuffer(data, dtype="<" + dtype.args[0]).reshape(shape, order=order)


def columns(path):
    root = decode(path)
    blocks, indices = root.state["_mgr"].args
    names = list(array(indices[0].args[1]["data"]))
    result = {}
    for block in blocks:
        data, positions, _ = block.args
        if isinstance(positions, Node) and type(positions).__name__ == "slice":
            places = range(*positions.args)
        else:
            places = array(positions)
        result.update({names[i]: col for i, col in zip(places, array(data), strict=True)})
    return result
