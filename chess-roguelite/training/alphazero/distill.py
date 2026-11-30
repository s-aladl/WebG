"""Supervised distillation experiment: train a network on teacher games
(scripts/training/teacher.mjs: the alpha-beta AI's choices as one-hot policy targets and
game outcomes as value targets), with the same AlphaZero loss. Validation is on
held-out games; the checkpoint with the lowest validation loss is kept.

    python -m alphazero.distill --init ../training-runs/az-v1/champions/champion-0003.wcnet \
        --shards ../training-runs/distill/teacher-ab600 --steps 2000 --output ../training-runs/distill/distilled.wcnet
"""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from .netfile import load_network, save_network
from .replay import ReplayBuffer, read_shard, shard_paths
from .train import evaluate, make_optimizer, train_steps


@torch.no_grad()
def agreement(model, buffer: ReplayBuffer, split: str, limit: int = 20000) -> float | None:
    """Share of positions where the network's top proposal is the target's top proposal."""
    pairs = buffer.indices(split)[:limit]
    if not len(pairs):
        return None
    model.eval()
    hits = 0
    for begin in range(0, len(pairs), 512):
        observations, actions, mask, policy, _ = buffer.batch(pairs[begin:begin + 512])
        logits, _ = model(observations, actions, mask)
        hits += int((logits.argmax(-1) == policy.argmax(-1)).sum())
    return hits / len(pairs)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--init", required=True)
    parser.add_argument("--shards", required=True, nargs="+", help="teacher shard directories")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--value-weight", type=float, default=1.0)
    parser.add_argument("--holdout", type=float, default=0.05)
    parser.add_argument("--check-every", type=int, default=250)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model, header = load_network(args.init)
    buffer = ReplayBuffer(10 ** 9, args.holdout)
    for directory in args.shards:
        for path in shard_paths(directory):
            buffer.add(read_shard(path))
    optimizer = make_optimizer(model, args.learning_rate, args.weight_decay)
    loss = lambda validation: validation["policy_loss"] + args.value_weight * validation["value_loss"] if validation else float("nan")
    history = [{"step": 0, "validation": evaluate(model, buffer, "validation"), "agreement": agreement(model, buffer, "validation")}]
    if history[0]["validation"] is None:
        print("no held-out games: keeping the final checkpoint", flush=True)
    best = (loss(history[0]["validation"]), 0, copy.deepcopy(model.state_dict()))
    started = time.perf_counter()
    for step in range(args.check_every, args.steps + 1, args.check_every):
        metrics = train_steps(model, optimizer, buffer, args.check_every, args.batch_size, rng, value_weight=args.value_weight)
        validation = evaluate(model, buffer, "validation")
        entry = {"step": step, "train": {k: metrics[k] for k in ("policy_loss", "value_loss")}, "validation": validation, "agreement": agreement(model, buffer, "validation")}
        history.append(entry)
        print(json.dumps({"step": step, "validation": {k: round(v, 4) for k, v in (validation or {}).items()}, "agreement": entry["agreement"]}), flush=True)
        score = loss(validation)
        if not validation or score < best[0] or np.isnan(best[0]):
            best = (score, step, copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[2])
    save_network(args.output, model, {"name": Path(args.output).stem, "init": str(args.init), "teacher": [str(s) for s in args.shards], "step": best[1]})
    report = {"init": str(args.init), "shards": args.shards, "samples": len(buffer), "train": int(len(buffer.indices("train"))),
              "validation": int(len(buffer.indices("validation"))), "best_step": best[1], "seconds": time.perf_counter() - started,
              "settings": vars(args), "history": history}
    Path(args.output).with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"output": args.output, "best_step": best[1], "samples": len(buffer)}))


if __name__ == "__main__":
    main()
