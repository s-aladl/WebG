"""`.wcnet` network files read by src/ai/network/inference.ts.

Layout: b'WCNN', uint32 little-endian header length, UTF-8 JSON header, zero
padding to a 4-byte boundary, then float32 little-endian tensors in header
order. Tensor names and shapes are PyTorch state_dict entries ([out, in]).
"""

import json
import os
import struct
from pathlib import Path

import numpy as np
import torch

from .model import PolicyValueNet, parameter_count
from .schema import ACTION_SIZE, FEATURE_VERSION, OBSERVATION_SIZE

MAGIC = b"WCNN"
FORMAT = "wildcard-chess-net"


def network_bytes(model: PolicyValueNet, metadata: dict | None = None) -> bytes:
    state = {name: tensor.detach().cpu().to(torch.float32).contiguous() for name, tensor in model.state_dict().items()}
    tensors, offset, chunks = [], 0, []
    for name, tensor in state.items():
        data = tensor.numpy().astype("<f4").tobytes()
        tensors.append({"name": name, "shape": list(tensor.shape), "offset": offset, "length": int(tensor.numel())})
        chunks.append(data)
        offset += len(data)
    header = {
        "format": FORMAT, "version": 1, "featureVersion": FEATURE_VERSION,
        "observationSize": OBSERVATION_SIZE, "actionSize": ACTION_SIZE,
        "hidden": model.hidden_size, "contextFeatures": model.context_features,
        "valueActivation": model.value_activation, "parameters": parameter_count(model),
        "tensors": tensors, "metadata": metadata or {},
    }
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    prefix = MAGIC + struct.pack("<I", len(encoded)) + encoded
    prefix += b"\0" * (-len(prefix) % 4)
    return prefix + b"".join(chunks)


def save_network(path, model: PolicyValueNet, metadata: dict | None = None) -> None:
    """Write atomically, so readers never observe a partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(network_bytes(model, metadata))
    os.replace(temporary, path)


def read_header(data: bytes) -> tuple[dict, int]:
    if data[:4] != MAGIC:
        raise ValueError("Not a wildcard-chess network file.")
    (length,) = struct.unpack("<I", data[4:8])
    header = json.loads(data[8:8 + length].decode("utf-8"))
    if header.get("format") != FORMAT or header.get("version") != 1:
        raise ValueError("Unsupported network file format.")
    if header.get("featureVersion") != FEATURE_VERSION or header.get("observationSize") != OBSERVATION_SIZE \
            or header.get("actionSize") != ACTION_SIZE:
        raise ValueError("Network feature schema is incompatible.")
    start = 8 + length
    return header, start + (-start % 4)


def load_network(path, device: str | torch.device = "cpu") -> tuple[PolicyValueNet, dict]:
    data = Path(path).read_bytes()
    header, start = read_header(data)
    model = PolicyValueNet(header["hidden"], header["contextFeatures"], header["valueActivation"])
    state = {}
    for tensor in header["tensors"]:
        begin = start + tensor["offset"]
        values = np.frombuffer(data, dtype="<f4", count=tensor["length"], offset=begin)
        state[tensor["name"]] = torch.from_numpy(values.copy()).reshape(tensor["shape"])
    model.load_state_dict(state, strict=True)
    return model.to(device), header
