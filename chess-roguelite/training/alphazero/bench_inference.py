"""Inference benchmark: PyTorch eager vs ONNX Runtime on real replay positions.

Exports the network to ONNX (dynamic batch and action count), checks output parity,
and times single-position latency (what search needs: one leaf at a time) and
batched throughput, on one CPU thread. scripts/benchmarks/inference.mjs times the
TypeScript forward pass on the same positions; docs/ai.md compares them.

    python -m alphazero.bench_inference --network ../models/az-v1-champion-0003.wcnet \
        --shard ../training-runs/az-v1/selfplay/iter-0005/shard-0000.wcrb
"""

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from .netfile import load_network
from .replay import ReplayBuffer, read_shard


def timed(function, repeats: int) -> float:
    function()  # warm-up
    started = time.perf_counter()
    for _ in range(repeats):
        function()
    return (time.perf_counter() - started) / repeats


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--network", required=True)
    parser.add_argument("--shard", required=True, nargs="+")
    parser.add_argument("--positions", type=int, default=200)
    parser.add_argument("--onnx", default=None, help="where to write the exported model (default: the system temp folder)")
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    model, header = load_network(args.network)
    model.eval()
    buffer = ReplayBuffer(10 ** 9)
    for path in args.shard:
        buffer.add(read_shard(path))
    pairs = buffer.indices("train")[: args.positions]
    singles = [buffer.batch(pairs[i:i + 1]) for i in range(len(pairs))]
    actions_per_position = float(np.mean([s[1].shape[1] for s in singles]))

    onnx_path = Path(args.onnx) if args.onnx else Path(tempfile.gettempdir()) / f"{Path(args.network).stem}.onnx"
    sample = singles[0]
    torch.onnx.export(model, sample[:3], onnx_path, input_names=["observations", "actions", "mask"], output_names=["logits", "value"],
                      dynamic_axes={"observations": {0: "batch"}, "actions": {0: "batch", 1: "count"}, "mask": {0: "batch", 1: "count"},
                                    "logits": {0: "batch", 1: "count"}, "value": {0: "batch"}}, opset_version=17, dynamo=False)
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), options, providers=["CPUExecutionProvider"])
    feed = lambda batch: {"observations": batch[0].numpy(), "actions": batch[1].numpy(), "mask": batch[2].numpy()}

    worst = 0.0
    with torch.no_grad():
        for batch in singles[:50]:
            logits, value = model(*batch[:3])
            onnx_logits, onnx_value = session.run(None, feed(batch))
            worst = max(worst, float(np.abs(onnx_logits - logits.numpy()).max()), float(np.abs(onnx_value - value.numpy()).max()))

    def torch_singles():
        with torch.no_grad():
            for batch in singles:
                model(*batch[:3])

    def onnx_singles():
        for batch in singles:
            session.run(None, feed(batch))

    batched = buffer.batch(pairs[:64])

    def torch_batch():
        with torch.no_grad():
            model(*batched[:3])

    def onnx_batch():
        session.run(None, feed(batched))

    report = {
        "network": str(args.network), "parameters": header["parameters"], "positions": len(singles), "actionsPerPosition": actions_per_position,
        "threads": 1, "onnxFile": str(onnx_path), "onnxBytes": onnx_path.stat().st_size, "onnxMaxAbsDifference": worst,
        "torchSingleMs": 1000 * timed(torch_singles, 3) / len(singles), "onnxSingleMs": 1000 * timed(onnx_singles, 3) / len(singles),
        "torchBatch64MsPerPosition": 1000 * timed(torch_batch, 20) / 64, "onnxBatch64MsPerPosition": 1000 * timed(onnx_batch, 20) / 64,
        "torch": torch.__version__, "onnxruntime": ort.__version__,
    }
    print(json.dumps(report, indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
